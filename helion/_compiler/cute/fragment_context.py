"""Shared state and primitives of the computed-fragment emitters.

``FragmentContext`` holds the per-root compile state (thread count, shared-memory
allocator, scopes, the active snapshot / local-atomic owners) and the primitive
operations every emitter composes: symbol rendering, element loops over a
staged tile, allocation and materialization of fragments, predicates and
barriers.  The ``Fragment`` recipe type and the logical-shape proof live here
too so the emitter mixins and their analyses import them without importing
the root owner (``computed_fragment``)."""

from __future__ import annotations

import ast
from contextlib import contextmanager
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field
import functools
import itertools
from itertools import pairwise
import math
import operator
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import sympy
import torch
from torch.fx import Node

from ... import exc
from ...language import _tracing_ops
from ...language import atomic_ops
from ...language import creation_ops
from ...language import inline_asm_ops
from ...language import matmul_ops
from ...language import memory_ops
from ...language import scan_ops
from ...language import tile_ops
from ...language import view_ops
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..host_function import HostFunction
from ..inductor_lowering import PointwiseLowering
from ..inductor_lowering import ReductionLowering
from ..inductor_lowering import size1_reduction_positions
from ..variable_origin import GridOrigin
from ..variable_origin import TileBeginOrigin
from ..variable_origin import TileEndOrigin
from ..variable_origin import TileExtentOrigin
from ..variable_origin import TileIdOrigin
from .dead_zero_atomics import dead_zero_atomic_results
from .dtypes import cute_cast_text
from .fragment_domain import BroadcastAxis
from .fragment_domain import OwnershipMask
from .fragment_domain import OwnershipTerm
from .fragment_domain import broadcast_ownership
from .fragment_domain import ownership_by_axis
from .fragment_domain import ownership_terms
from .fragment_domain import render_ownership
from .fragment_reshape import RESHAPES
from .fragment_storage import aligned_shared_bytes
from .fragment_storage import configured_fragment_expr
from .fragment_storage import metadata_guarded
from .handler_ops import converted_scalar
from .handler_ops import kernel_has_signed_integer_extrema
from .local_atomic_registers import MAX_SLOTS
from .local_atomic_registers import local_atomic_register_chains
from .private_scalar_loops import private_scalar_loop_nodes
from .register_snapshots import SnapshotBinding
from .register_snapshots import SnapshotOwner
from .register_snapshots import snapshot_chains
from .register_snapshots import snapshot_logical_shape
from .scalar_fragment_assertion import check_literal_assignment
from .scalar_fragment_assertion import checked_predicate_wide
from .scalar_fragment_assertion import checked_scalar_wide
from .scalar_fragment_assertion import requires_assertion_owner
from .selection.ordered_selection import is_ordered_selection
from .selection.ordered_selection import ordered_selection_args
from .static_indexing import static_tensor_index
from .warp_results import warp_result_chain

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..device_function import SymbolArgument
    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST
    from .atomic_consumer_fusion import AtomicConsumerRegion
    from .fragment_expression import FragmentExpression
    from .fragment_shared_arena import SharedArenaPlan
    from .fragment_slab_loads import ScalarLoad
    from .fragment_slab_loads import SlabGroup
    from .scan_analysis import CompletedScan
    from .warp_producer_regions import WarpProducerRecorder


# The most slots per thread an element loop walks as a constexpr unroll.
UNROLLED_SLOTS = 16


def _resolve(value: object, values: dict[Node, object]) -> object:
    if isinstance(value, Node):
        return values[value]
    if isinstance(value, list):
        return [_resolve(item, values) for item in value]
    if isinstance(value, tuple):
        return tuple(_resolve(item, values) for item in value)
    return value


def _loop_carry_slots(node: Node) -> dict[int, int]:
    captured = cast("list[Node]", node.args[3])
    slots: dict[int, int] = {}
    for getitem in node.users:
        if getitem.target is not operator.getitem:
            # The loop's results are handed on whole: the call stands in the
            # graph of a rolled reduction, whose sweep the roller put around
            # a loop that binds the reduction to the variable it carries
            # (``KNOWN_GAPS.md``,
            # ``rolled-reduction-bound-by-a-for-loop-or-a-branch``).
            raise exc.BackendUnsupported(
                "cute",
                "a loop that binds a reduction whose sweep would enclose the loop",
            )
        output_index = cast("int", getitem.args[1])
        for user in getitem.users:
            if user.target is _tracing_ops._phi and user.args[1] is getitem:
                slots[output_index] = captured.index(cast("Node", user.args[0]))
    return slots


@dataclass(frozen=True)
class DenseSharedIndex:
    """The canonical zero-offset read of an allocator-owned shared tile."""

    name: str
    physical_shape: tuple[int, ...]

    def __call__(self, indices: tuple[str, ...]) -> str:
        return f"{self.name}[{FragmentContext.flatten(indices, self.physical_shape)}]"


class TileRead(NamedTuple):
    """How a recipe reads a staged tile: the byte of its first element, and the bytes
    between neighbours along each axis of the recipe."""

    tile: str
    start: int
    strides: tuple[int, ...]

    def subscript(
        self, items: Sequence[object], shape: tuple[int, ...]
    ) -> TileRead | None:
        """The read through ``recipe[items]``, a recipe of *shape*; None where the
        code does not state a position."""
        start = self.start
        strides: list[int] = []
        axis = 0
        for item in items:
            if item is None:
                strides.append(0)
                continue
            by = self.strides[axis]
            first = item
            if isinstance(item, slice):
                first, step = item.start or 0, item.step or 1
                if not isinstance(step, int):
                    return None
                strides.append(by * step)
            if not isinstance(first, int):
                return None
            start += first % shape[axis] * by
            axis += 1
        return TileRead(self.tile, start, (*strides, *self.strides[axis:]))


def subscript_reads(
    source: Fragment, items: Sequence[object]
) -> frozenset[TileRead] | None:
    """``tile_reads`` of ``source[items]``."""
    if source.tile_reads is None or 0 in source.shape:
        return None
    reads = {read.subscript(items, source.shape) for read in source.tile_reads}
    return None if None in reads else cast("frozenset[TileRead]", frozenset(reads))


# The domains that one question about a value has asked for (``ownership_by_axis``), by the
# identity of their values, and the numbers of the next ones. A value may be read twice in the next one
# (``torch.where(x == best, low, x)``), and that one twice in the one after it: asked
# anew for each read, the fifteenth would ask the first 32,768 times.
_asked_domains: ContextVar[
    tuple[
        dict[
            int,
            tuple[
                Fragment, tuple[tuple[BroadcastAxis, ...], tuple[OwnershipTerm, ...]]
            ],
        ],
        Iterator[int],
    ]
    | None
] = ContextVar("helion_cute_asked_domains", default=None)


@dataclass(frozen=True)
class Fragment:
    shape: tuple[int, ...]
    dtype: torch.dtype
    element: Callable[[tuple[str, ...]], str]
    resident: bool = False
    dependencies: tuple[Fragment, ...] = ()
    storage: str | None = None
    logical_domain: Callable[[tuple[str, ...]], tuple[OwnershipMask, ...]] | None = None

    snapshot: SnapshotBinding | None = None
    # A leaf whose recipe reads no memory at all (``hl.arange``, a tile index,
    # a constant): any lane may evaluate it at any coordinate for free.
    pure: bool = False
    # ``(start, step)`` of a one-dimensional ``hl.arange`` window with static
    # integer bounds: the index form the row-packet proof understands.
    affine: tuple[int, int] | None = None
    # A dtype cast or an order-preserving view of one staged tile: reading
    # it costs the same shared-memory access as reading the tile itself.
    cheap: bool = False
    # How this recipe reads each staged tile that it is made of; None when it reads
    # host memory, or a tile at other coordinates. ``FragmentContext.copy_skew``
    # spreads the lanes with them, and ``assign_carries`` relies on them to be all
    # reads but those of 0-d operands (``broadcast_reads``).
    tile_reads: frozenset[TileRead] | None = None
    # ``(row bytes, element bytes)`` of the staged tile this recipe reads,
    # when it is one tile read in its own element order.
    physical_row: tuple[int, int] | None = None
    # The host window a deferred load reads.
    window: HostWindow | None = None

    def read(self, indices: tuple[str, ...]) -> str:
        assert len(indices) == len(self.shape)
        return self.element(indices)

    def broadcast(self, indices: tuple[str, ...]) -> str:
        indices = indices[len(indices) - len(self.shape) :] if self.shape else ()
        return self.read(
            tuple(
                "0" if size == 1 else index
                for size, index in zip(self.shape, indices, strict=True)
            )
        )

    def domain(self, indices: tuple[str, ...]) -> tuple[OwnershipTerm, ...]:
        """Coordinate ownership, independent of a value or memory-load mask."""
        return ownership_terms(
            (
                *(
                    f"0 <= ({index}) and ({index}) < ({size})"
                    for index, size in zip(indices, self.shape, strict=True)
                ),
                *(self.logical_domain(indices) if self.logical_domain else ()),
            )
        )

    def broadcast_domain(self, indices: tuple[str, ...]) -> tuple[OwnershipTerm, ...]:
        question = _asked_domains.get()
        if question is None:
            token = _asked_domains.set(({}, itertools.count()))
            try:
                return self.broadcast_domain(indices)
            finally:
                _asked_domains.reset(token)
        asked, numbers = question
        if id(self) not in asked:
            # (Beside its value, which keeps its identity while it is here.)
            asked[id(self)] = (
                self,
                ownership_by_axis(self.domain, len(self.shape), next(numbers)),
            )
        return broadcast_ownership(asked[id(self)][1], self.shape, indices)


def broadcast_reads(
    values: Iterable[Fragment], rank: int
) -> frozenset[TileRead] | None:
    """``tile_reads`` of an elementwise recipe of *rank* axes over *values*."""
    result: set[TileRead] = set()
    for value in values:
        if value.pure or not value.shape:
            continue
        if value.tile_reads is None:
            return None
        lead = (0,) * (rank - len(value.shape))
        for read in value.tile_reads:
            strides = zip(value.shape, read.strides, strict=True)
            own = (0 if size == 1 else stride for size, stride in strides)
            result.add(read._replace(strides=(*lead, *own)))
    return frozenset(result)


@dataclass(frozen=True)
class HostTensor:
    name: str
    value: torch.Tensor
    # The ``_host_tensor`` node: its host expression and its uses name the
    # tensor where its placeholder is printed (``FragmentContext.sym``).
    node: Node | None = field(default=None, compare=False)


@dataclass(frozen=True)
class HostWindow:
    """An indexed host tensor: its subscripts and the address of a coordinate."""

    tensor: HostTensor
    indices: list[object]
    # The window coordinates that each subscript consumes.
    index_coordinates: list[tuple[int | None, ...]]
    # The pointer and the live predicate of one element.
    address: Callable[[tuple[str, ...]], tuple[str, str]]


@dataclass
class DirectStoreSink:
    """The host store that consumes an mma result straight from the lane
    registers (``emit_mma``): ``memory`` fills in the window's address
    recipe without emitting the staged walk, the lane loop writes through it,
    and the store node itself then lowers to nothing."""

    node: Node
    shape: tuple[int, ...] | None = None
    tensor: HostTensor | None = None
    address: Callable[[tuple[str, ...]], tuple[str, str]] | None = None
    # ``cute_fragment_vector_io``'s packet width when the window is proved to
    # walk whole aligned 16-byte packets: the two adjacent columns of one
    # lane then leave as one aligned vector store.
    lanes: int | None = None
    window: HostWindow | None = None
    # Whether the consumer guards each element with the predicate of
    # ``address``, which then carries the store's own mask as well.
    masked: bool = False


def _fragment_logical_shape(
    env: CompileEnvironment,
    node: Node,
    *,
    scalar_indexed_loads: bool = False,
    tensor_indexed_loads: bool = False,
    pure_inline_asm: bool = False,
    all_axis_reductions: bool = False,
    padded_reshape: bool = False,
    copies_in_order: Callable[[Node], bool] = lambda _: False,
    proven_domains: dict[Node, tuple[sympy.Expr, ...]] | None = None,
) -> tuple[sympy.Expr, ...] | None:
    """Prove fragment coordinates from producers, never padded fake capacity.

    Full slices and factories retain their declared extents. Pointwise operations
    broadcast those extents; layout changes must prove the same logical mapping.
    Unknown captures and padding-changing reshapes decline. A padded reshape
    only asks which surviving axes are full. Keep its additional producer
    proofs local to that check. A repeat has the lengths of all copies where
    ``copies_in_order`` says that no padding lies between them.

    A tile's index and a squeeze have a shape only in a kernel that takes no
    signed-integer extremum
    (``handler_ops.kernel_has_signed_integer_extrema``); the same holds for
    inline assembly in the row of a sort or top-k
    (``_static_selection_extent``).
    The backend keys the chains of such extrema that it recognizes, and an
    unkeyed chain returns wrong elements (KNOWN_GAPS.md,
    ptxas-signed-extrema-chains).  These three producers make sorts, top-ks
    and bounded gathers provable that were not, and until that gap is closed
    they add none to a kernel that can hold such a chain.  The unit is the
    kernel, not the row: a chain's links and the row need not meet in one
    proof, since a loop's body is a graph of its own and a gather's source
    and index are proved apart.
    """
    memo: dict[Node, tuple[sympy.Expr, ...] | None] = {}

    @functools.cache
    def kernel_has_extrema() -> bool:
        return kernel_has_signed_integer_extrema(node)

    def dimension(value: object) -> sympy.Expr:
        if isinstance(value, Node):
            value = value.meta["val"]
        if isinstance(value, torch.SymInt):
            value = value._sympy_()
        return env.specialize_expr(sympy.sympify(value))

    def fake_shape(value: torch.Tensor) -> tuple[sympy.Expr, ...]:
        return tuple(dimension(size) for size in value.shape)

    def equal(a: sympy.Expr, b: sympy.Expr) -> bool:
        return sympy.expand(a) == sympy.expand(b)

    def broadcast(
        shapes: Sequence[tuple[sympy.Expr, ...]],
    ) -> tuple[sympy.Expr, ...] | None:
        rank = max(map(len, shapes))
        result: list[sympy.Expr] = [sympy.Integer(1)] * rank
        for shape in shapes:
            for axis, size in enumerate(shape, start=rank - len(shape)):
                if size == 1:
                    continue
                if result[axis] != 1 and not equal(result[axis], size):
                    return None
                result[axis] = size
        return tuple(result)

    def infer(source: Node) -> tuple[sympy.Expr, ...] | None:
        if proven_domains is not None and source in proven_domains:
            return proven_domains[source]
        if source in memo:
            return memo[source]
        memo[source] = None
        result = calculate(source)
        memo[source] = result
        return result

    def calculate(source: Node) -> tuple[sympy.Expr, ...] | None:
        value = source.meta.get("val")
        if padded_reshape and "output_nodes" in source.meta:
            value = source.meta["val"][source.meta["output_index"]]
        if not isinstance(value, torch.Tensor):
            return None
        target = source.target
        if pure_inline_asm and target is inline_asm_ops.inline_asm_elementwise:
            from .bounded_gather import inline_asm_shape

            return inline_asm_shape(source, infer, dimension)
        if all_axis_reductions:
            from .bounded_gather import all_axis_reduction_shape

            reduced = all_axis_reduction_shape(source, infer, dimension)
            if reduced is not None:
                return reduced
        if target is memory_ops.load:
            tensor_node = cast("Node", source.args[0])
            tensor = tensor_node.meta.get("val")
            if not isinstance(tensor, torch.Tensor):
                return None
            tensor_shape = (
                tuple(dimension(size) for size in tensor.shape)
                if tensor_node.target is _tracing_ops._host_tensor
                else infer(tensor_node)
            )
            if tensor_shape is None:
                return None
            index_shapes = {}
            if tensor_indexed_loads:
                from .bounded_gather import indexed_load_shapes

                index_shapes = indexed_load_shapes(
                    env, cast("list[object]", source.args[1]), infer, dimension
                )
                if index_shapes is None:
                    return None
            sizes: list[sympy.Expr] = []
            axis = 0
            for ordinal, index in enumerate(cast("list[object]", source.args[1])):
                if index is None:
                    sizes.append(sympy.Integer(1))
                    continue
                if index == slice(None):
                    sizes.append(tensor_shape[axis])
                elif isinstance(index, Node):
                    proxy = index.meta.get("val")
                    if isinstance(proxy, torch.Tensor):
                        if ordinal not in index_shapes:
                            return None
                        sizes.extend(index_shapes[ordinal])
                    elif isinstance(proxy, torch.SymInt):
                        bid = env.resolve_block_id(proxy)
                        if (
                            bid is None
                            or proxy._sympy_() != env.block_sizes[bid].var._sympy_()
                        ):
                            if not scalar_indexed_loads:
                                return None
                            # A scalar grid/load index removes this source axis;
                            # it does not determine any gathered-axis capacity.
                        else:
                            sizes.append(dimension(proxy))
                elif not isinstance(index, int):
                    return None
                axis += 1
            sizes.extend(tensor_shape[axis:])
            return tuple(sizes)
        if target is torch.ops.prims.iota.default:
            return (dimension(source.args[0]),)
        if target is tile_ops.tile_index:
            # One coordinate per element of the tile: the block's extent, as
            # a load subscripted by the tile reports it.
            return None if kernel_has_extrema() else (dimension(source.args[0]),)
        if target in (creation_ops.full, torch.ops.aten.full.default):
            return tuple(
                dimension(size) for size in cast("list[object]", source.args[0])
            )
        if target is torch.ops.aten.scalar_tensor.default or (
            padded_reshape and target is _tracing_ops._constant_tensor
        ):
            return ()
        if target is operator.getitem:
            parent = source.args[0]
            if not isinstance(parent, Node):
                return None
            if padded_reshape and "output_nodes" in parent.meta:
                # The variance and the mean of ``torch.var_mean``.
                return infer(parent)
            if not is_ordered_selection(parent):
                return None
            arguments = ordered_selection_args(parent)
            if arguments is None:
                return None
            source_node, k, *_ = arguments
            shape = infer(source_node)
            if not shape:
                return None
            return (*shape[:-1], dimension(k)) if k is not None else shape
        if target is torch.ops.aten.gather.default:
            return infer(cast("Node", source.args[2]))
        if (
            padded_reshape
            and target is atomic_ops.atomic_add
            and cast("Node", source.args[0]).target is creation_ops.full
        ):
            # A local fetch-add returns one old value per index.
            indices = cast("list[object]", source.args[1])
            if len(indices) == 1 and isinstance(index := indices[0], Node):
                return infer(index)
            return None
        tensors = [
            n
            for n in source.all_input_nodes
            if isinstance(n.meta.get("val"), torch.Tensor)
        ]
        if not tensors:
            return None
        shapes = [infer(n) for n in tensors]
        if any(shape is None for shape in shapes):
            return None
        inputs = cast("list[tuple[sympy.Expr, ...]]", shapes)
        first = inputs[0]
        if padded_reshape and target is matmul_ops.dot:
            # Only the batch axes broadcast. Read the operands by position
            # because all_input_nodes lists a repeated operand only once.
            lhs, rhs = (infer(cast("Node", arg)) for arg in source.args[:2])
            if lhs is None or rhs is None or len(lhs) < 2 or len(rhs) < 2:
                return None
            batch = broadcast((lhs[:-2], rhs[:-2]))
            return None if batch is None else (*batch, lhs[-2], rhs[-1])
        if target in (
            _tracing_ops._mask_to,
            _tracing_ops._new_var,
            scan_ops._associative_scan,
            torch.ops.aten.alias.default,
            torch.ops.aten.clone.default,
            torch.ops.aten.view.dtype,
        ):
            return first
        static = static_tensor_index(source) if padded_reshape else None
        if target is view_ops.subscript or static is not None:
            indices = (
                static[1]
                if static is not None
                else cast("list[object]", source.args[1])
            )
            subscript_shape: list[sympy.Expr] = []
            axis = 0
            for index in indices:
                if index is None:
                    subscript_shape.append(sympy.Integer(1))
                    continue
                if index == slice(None):
                    subscript_shape.append(first[axis])
                elif static is not None and isinstance(index, slice):
                    # The slice was normalized against the physical extent.
                    extent = dimension(tensors[0].meta["val"].shape[axis])
                    if not equal(first[axis], extent):
                        return None
                    length = len(range(index.start, index.stop, index.step))
                    subscript_shape.append(sympy.Integer(length))
                elif not isinstance(index, int):
                    return None
                axis += 1
            return (*subscript_shape, *first[axis:])
        if target is torch.ops.aten.permute.default:
            return tuple(first[axis] for axis in cast("list[int]", source.args[1]))
        if target is torch.ops.aten.unsqueeze.default:
            axis = cast("int", source.args[1]) % (len(first) + 1)
            return (*first[:axis], sympy.Integer(1), *first[axis:])
        if target in (
            torch.ops.aten.squeeze.default,
            torch.ops.aten.squeeze.dim,
            torch.ops.aten.squeeze.dims,
        ):
            # A squeeze drops the axes it names whose size is one and keeps
            # every other coordinate, as the emitter's singleton view does.
            physical = fake_shape(cast("torch.Tensor", tensors[0].meta["val"]))
            if len(physical) != len(first) or kernel_has_extrema():
                return None
            if target is torch.ops.aten.squeeze.default:
                named = list(range(len(first)))
            else:
                dims = source.args[1]
                named = [
                    cast("int", dim) % max(len(first), 1)
                    for dim in (dims if isinstance(dims, (list, tuple)) else [dims])
                ]
            dropped = {axis for axis in named if first and physical[axis] == 1}
            if (
                any(first[axis] != 1 for axis in dropped)
                or len(first) - len(dropped) != value.ndim
            ):
                return None
            return tuple(size for axis, size in enumerate(first) if axis not in dropped)
        if target in RESHAPES:
            # The emitter flattens physical coordinates. A reshape of a padded
            # axis cannot be justified just by matching logical element counts.
            physical = fake_shape(cast("torch.Tensor", tensors[0].meta["val"]))
            if any(not equal(a, b) for a, b in zip(first, physical, strict=True)):
                return None
            result = fake_shape(value)
            if not equal(sympy.prod(first), sympy.prod(result)):
                return None
            return result
        if target is torch.ops.aten.repeat.default:
            copies = cast("list[int]", source.args[1])
            new = (sympy.Integer(1),) * (len(copies) - len(first))
            lanes = new + fake_shape(cast("torch.Tensor", tensors[0].meta["val"]))
            axes = [*zip(new + first, lanes, copies, strict=True)]
            if not copies_in_order(source) and any(
                n != 1 and not equal(a, b) for a, b, n in axes
            ):
                return None
            return tuple(sympy.Mul(size, n) for size, _, n in axes)
        if target is torch.ops.aten.expand.default:
            result = tuple(
                dimension(size) for size in cast("list[object]", source.args[1])
            )
            new = (sympy.Integer(1),) * (len(result) - len(first))
            padded = new + first
            if padded_reshape:
                # An axis that is not broadcast keeps its length, also where its
                # size counts the padding.
                lanes = new + fake_shape(cast("torch.Tensor", tensors[0].meta["val"]))
                result = tuple(
                    a if b == -1 or (n != 1 and equal(n, b)) else b
                    for a, n, b in zip(padded, lanes, result, strict=True)
                )
            if any(
                a != 1 and not equal(a, b) for a, b in zip(padded, result, strict=True)
            ):
                return None
            return result
        if isinstance(source.meta.get("lowering"), ReductionLowering):
            if padded_reshape:
                # As in reduced_fragment, a mean or variance supplies the
                # axes of its internal sums. Padding there leaves the free
                # coordinates unchanged.
                original = source.meta.get("orig_node", source)
                axes = set(
                    ReductionLowering._get_reduction_dims(
                        original, tensors[0].meta["val"]
                    )
                )
                keepdim = value.ndim == len(first)
            else:
                # Dimension-list reductions remove axes without reinterpreting the
                # remaining coordinates. Other reduction signatures are unproved.
                if (
                    len(source.args) < 2
                    or not isinstance(source.args[1], (list, tuple))
                    or not source.args[1]
                ):
                    return None
                axes = {axis % len(first) for axis in cast("list[int]", source.args[1])}
                physical = fake_shape(cast("torch.Tensor", tensors[0].meta["val"]))
                if any(not equal(first[axis], physical[axis]) for axis in axes):
                    return None
                keepdim = (
                    source.args[2]
                    if len(source.args) > 2
                    else source.kwargs.get("keepdim", False)
                )
            return tuple(
                sympy.Integer(1) if axis in axes else size
                for axis, size in enumerate(first)
                if keepdim or axis not in axes
            )
        if (
            isinstance(source.meta.get("lowering"), PointwiseLowering)
            or target is torch.ops.aten.where.self
            or (
                padded_reshape
                and target in (torch.ops.aten.fmin.default, torch.ops.aten.fmax.default)
            )
        ):
            broadcast_shape = broadcast(inputs)
            if broadcast_shape is None:
                return None
            if len(broadcast_shape) > value.ndim:
                # A reduction over extent-1 dims, which inductor lowers
                # element-wise: the result keeps its input's other dims.
                widest = max((n.meta["val"] for n in tensors), key=lambda t: t.ndim)
                positions = size1_reduction_positions(widest.shape, value.shape)
                if positions is None:
                    return None
                kept: list[sympy.Expr] = [sympy.Integer(1)] * value.ndim
                for axis, position in enumerate(positions):
                    if position >= 0:
                        kept[position] = broadcast_shape[axis]
                return tuple(kept)
            return broadcast_shape
        return None

    return infer(node)


def _static_selection_extent(
    env: CompileEnvironment,
    source: Node,
    copies_in_order: Callable[[Node], bool] = lambda _: True,
) -> int | None:
    # An integer row index removes a dimension; a remaining full slice
    # still has its source tensor's logical width (including unpadded tails).
    # Inline assembly gives the row a length where a tile's index and a
    # squeeze have one (``_fragment_logical_shape``): in a kernel that takes
    # no signed-integer extremum. The emitter knows which repeats of a padded
    # row have their copies in order, and refuses the selection of another.
    shape = _fragment_logical_shape(
        env,
        source,
        scalar_indexed_loads=True,
        tensor_indexed_loads=True,
        pure_inline_asm=not kernel_has_signed_integer_extrema(source),
        copies_in_order=copies_in_order,
    )
    if not shape:
        return None
    width = shape[-1]
    # Dynamic or tiled selected extents remain unsupported by this owner.
    return int(width) if width.is_Integer and int(width) > 0 else None


class FragmentContext:
    """Per-root compile state plus the primitives the fragment emitters share."""

    # Tile staging knobs (``cute_fragment_padded_rows``,
    # ``cute_fragment_unrolled_loops``, ``cute_fragment_vector_io``,
    # ``cute_fragment_batched_loads``, ``cute_fragment_split_k``,
    # ``cute_fragment_slab_loads``); the config sets them in ``__init__``.
    padded_rows = False
    unrolled_loops = False
    vector_io = False
    batched_loads = False
    split_k = False
    mma_rows = False
    pending_barrier = False
    slab_plan: Mapping[Node, SlabGroup] = MappingProxyType({})

    def graph(
        self,
        graph: torch.fx.Graph,
        values: dict[Node, object],
        *,
        output_indices: frozenset[int] | None = None,
        private_loop_outputs: dict[int, tuple[Node, Fragment]] | None = None,
    ) -> object:
        """Walk a (nested) graph, binding every node's lowering into ``values``.

        The control-flow emitters call back into the walk for their bodies;
        ``FragmentCompiler`` provides it. A proved branch projection can retain
        only selected return slots; it still emits every node and effect.
        A loop may offer its private input/output buffers to a complete
        transition. Returning an offered buffer by identity means its final
        value is already visible to the CTA; lowering that cannot guarantee
        this clears the offer before returning ordinary graph results.
        """
        raise NotImplementedError

    def __init__(self, cg: GenerateAST, graphs: list[GraphInfo] | None = None) -> None:
        self.cg = cg
        self.df = cg.device_function
        self.env = CompileEnvironment.current()
        self.offsets: dict[int, str] = {}
        self.bounds: dict[int, str] = {}
        # Nested loops may reuse a block ID. Key each interval by its induction variable.
        self.tile_intervals: dict[str, tuple[int, int]] = {}
        self.stride_operands: dict[str, tuple[str, str, str]] = {}
        self.host_step_statements: list[ast.stmt] = []
        self.host_step_arguments: list[SymbolArgument] = []
        self.checked_domains: dict[str, range] = {}
        self.checked_root = requires_assertion_owner(self.env.config_spec)
        self.allocator = ""
        self.smem_bytes = 0
        self.buffers: list[tuple[str, torch.dtype, int]] = []
        self.buffer_interference: set[frozenset[str]] = set()
        self.shared_arena_plan: SharedArenaPlan | None = None
        self.shared_arena_name = ""
        self.scopes: list[dict[Node, object]] = []
        self.scope_uses: list[dict[Node, int]] = []
        self.held: list[object] = []
        self.threads = cast("int", self.df.config.get("cute_fragment_threads", 128))
        self.used_gathered_bf16_fold = False
        self.used_async_gathered_page = False
        self.used_gathered_direct_store = False
        self.needs_gathered_softmax_runtime = False
        self.thread = ""
        self.block_volume: str | None = None
        self.padded_rows = bool(self.df.config.get("cute_fragment_padded_rows", False))
        self.unrolled_loops = bool(
            self.df.config.get("cute_fragment_unrolled_loops", False)
        )
        # Tile transport knobs: 16-byte row packets for proved host windows
        # (``cute_fragment_vector_io``) and one barrier per run of
        # independent host loads (``cute_fragment_batched_loads``).
        self.vector_io = bool(self.df.config.get("cute_fragment_vector_io", False))
        self.batched_loads = bool(
            self.df.config.get("cute_fragment_batched_loads", False)
        )
        # ``cute_fragment_split_k``: idle warps of an mma phase take a
        # share of K (partials summed at the read).
        self.split_k = bool(self.df.config.get("cute_fragment_split_k", False))
        # ``cute_fragment_mma_rows``: the mma lanes walk whole tile rows
        # and evaluate each row's A words once for all of its column tiles.
        self.mma_rows = bool(self.df.config.get("cute_fragment_mma_rows", False))
        # A load phase emitted without its trailing barrier: the next node
        # that is not another independent host load issues it.
        self.pending_barrier = False
        # An ``mma.sync`` phase was emitted: the generated module needs
        # the helpers' import, added once the root is committed (a capacity
        # decline of the scratch body must leave the module untouched).
        self.wants_mma_preamble = False
        # Whether a product over the whole tiles of a loop may take the tensor cores,
        # and whether one did.
        self.whole_tile_products = True
        self.used_whole_tile_products = False
        # Host stores already written by the mma lanes of the dot they
        # consume (``DirectStoreSink``): the store node lowers to nothing.
        self.direct_stores: set[Node] = set()
        # A view with no proved logical layout keeps its physical read and
        # the masking behavior of its consumers.
        self.physical_views: set[Node] = set()
        # The repeats whose copies follow each other without the padding of the axis.
        self.copies_in_order: set[Node] = set()
        # The graph walk's active atomic-consumer region and producer-cache
        # nodes: a dot inside either keeps its staged result.
        self.active_region: AtomicConsumerRegion | None = None
        self.cache_nodes: frozenset[Node] = frozenset()
        # Whether that takes the values many elements read (``shares_row_values``).
        self.row_values = False
        self.sym_indices: dict[sympy.Symbol, str] = {}
        self.expression: FragmentExpression | None = None
        self.lazy_opaque_producers: frozenset[Node] = frozenset()
        self.local_allocations: frozenset[Node] = frozenset()
        self.local_logical_sizes: dict[int, int] = {}
        self.local_storage: list[Fragment] = []
        self.pending_local_atomics: set[str] = set()
        self.scalar_ordered_tickets: dict[Node, Fragment] = {}
        self.graphs = cg.codegen_graphs if graphs is None else graphs
        # ``cute_fragment_slab_loads``: repeated static windows of one tensor
        # read views of a slab staged once at the start of the root.
        self.slab_plan = {}
        # The uniform scalar loads (a varlen slab's row offset and limit)
        # read once per CTA ahead of the slabs: load -> the DSL variable.
        self.slab_scalars: dict[ScalarLoad, str] = {}
        if self.df.config.get("cute_fragment_slab_loads", False):
            from .fragment_slab_loads import plan_slab_loads

            self.slab_plan = plan_slab_loads(self.env, self.graphs)
        self.dead_zero_results = (
            dead_zero_atomic_results(self.graphs, self.env)
            if self.df.config.get("cute_fragment_skip_zero_atomics", False)
            else frozenset()
        )
        self.private_scalar_loops = (
            private_scalar_loop_nodes(self.graphs)
            if self.df.config.get("cute_fragment_private_scalar_loops", False)
            else frozenset()
        )
        self.folded_row_sums: dict[Node, Fragment] = {}
        self.warp_result_nodes: dict[Node, int] = {}
        if self.df.config.get("cute_fragment_warp_results", False):
            for graph in self.graphs:
                for node in graph.graph.nodes:
                    self.warp_result_nodes.update(
                        warp_result_chain(node, self.env, self.threads)
                    )

        self.warp_producer_recorder: WarpProducerRecorder | None = None
        self.scan_plans: dict[Node, CompletedScan] = {}
        self.scan_reductions: dict[Node, CompletedScan] = {}
        self.scan_pending: list[tuple[Fragment, Callable, torch.dtype, str]] = []
        self.snapshot_owner: SnapshotOwner | None = None
        self.snapshot_loads: set[Node] = set()
        self.register_snapshot_buffers: dict[str, int] = {}
        self.snapshot_reductions: set[Node] = set()
        self.snapshot_shapes: set[tuple[int, ...]] = set()
        if self.df.config.get("cute_fragment_register_snapshots", False):
            for node, chain in snapshot_chains(self.graphs, self.env).items():
                shape = self.shape(node.meta["val"].shape)
                if len(shape) == 1 and 0 < shape[0] <= self.threads * MAX_SLOTS:
                    if self.warp_result_nodes.keys() & chain:
                        continue
                    self.snapshot_loads.add(node)
                    self.snapshot_shapes.add(shape)
                    self.snapshot_shapes.add(self.shape(snapshot_logical_shape(node)))
                    self.snapshot_reductions.update(
                        item
                        for item in chain
                        if isinstance(item.meta.get("lowering"), ReductionLowering)
                    )

            if not self.snapshot_loads and any(
                graph.graph_id
                in self.env.config_spec.cute_fragment_register_snapshots_root_ids
                for graph in self.graphs
            ):
                raise exc.InvalidConfig(
                    "register snapshot root has no eligible immutable owner slots"
                )

        # What is computed from a load of ``cute_fragment_register_loads``, and its stores.
        self.register_load_users: set[Node] = set()
        self.local_register_nodes: set[Node] = set()
        self.local_register_slot: str | None = None
        self.iteration_local_returns: frozenset[Node] = frozenset()
        self.iteration_owner: SnapshotOwner | None = None
        self.iteration_defined: set[Node] = set()
        if self.df.config.get("cute_fragment_local_atomic_registers", False):
            for node, chain in local_atomic_register_chains(
                self.graphs, self.env
            ).items():
                if self.warp_result_nodes.keys() & chain:
                    continue
                fake = cast("torch.Tensor", node.meta["val"])
                count = math.prod(self.shape(fake.shape))
                if 0 < count <= self.threads * MAX_SLOTS:
                    self.local_register_nodes.update(chain)

    @contextmanager
    def snapshot_scope(
        self, index: str, slot: str, size: int
    ) -> Generator[None, None, None]:
        previous = self.snapshot_owner
        if (size,) in self.snapshot_shapes:
            self.snapshot_owner = SnapshotOwner(index, slot, size)
        try:
            yield
        finally:
            self.snapshot_owner = previous

    def begin(self) -> None:
        self.allocator = self.df.new_var("fragment_smem")
        self.thread = self.df.new_var("fragment_thread")

    @contextmanager
    def iteration_scope(self, index: str, size: int) -> Generator[None, None, None]:
        """A returned scalar is valid only in this active owner's iteration."""
        assert self.iteration_owner is None and not self.iteration_defined
        self.iteration_owner = SnapshotOwner(index, "", size)
        try:
            yield
        finally:
            self.iteration_owner = None
            self.iteration_defined.clear()

    def allocations(self) -> list[ast.AST]:
        if self.shared_arena_plan is not None:
            plan = self.shared_arena_plan
            arena = self.shared_arena_name
            assert arena
            views: list[ast.AST] = []
            for view in plan.views:
                dtype = self.dtype(view.dtype)
                tensor = f"cute.make_tensor(cute.recast_ptr({arena}.iterator + {view.offset}, dtype={dtype}), cute.make_layout(({view.count},)))"
                if view.dtype == torch.bool:
                    # Boolean pointers use i8 storage. Recasting the tensor
                    # retains the semantic dtype that make_tensor cannot infer.
                    tensor = f"cute.recast_tensor({tensor}, {dtype})"
                views.append(statement_from_string(f"{view.name} = {tensor}"))
            return [
                statement_from_string(
                    f"{self.allocator} = cutlass.utils.SmemAllocator()"
                ),
                statement_from_string(
                    f"{arena} = {self.allocator}.allocate_tensor(cutlass.Uint8, cute.make_layout(({plan.byte_size},)), byte_alignment=16)"
                ),
                *views,
            ]
        return [
            statement_from_string(f"{self.allocator} = cutlass.utils.SmemAllocator()"),
            *[
                statement_from_string(
                    f"{name} = {self.allocator}.allocate_tensor({self.dtype(dtype)}, cute.make_layout(({count},)), byte_alignment=16)"
                )
                for name, dtype, count in self.buffers
            ],
        ]

    def metadata_guarded(self, expr: sympy.Expr) -> bool:
        return metadata_guarded(self.env, expr)

    def configured_expr(self, value: sympy.Basic) -> sympy.Basic:
        return configured_fragment_expr(self.env, value, self.df.resolved_block_size)

    def extent(self, value: object) -> int:
        resolved = self.static_extent(value)
        if resolved is None:
            raise exc.InvalidConfig(
                f"computed fragments require static local extents: {value}"
            )
        return resolved

    def record_tile_interval(self, bid: int, begin: object, end: object) -> None:
        if not isinstance(begin, (int, torch.SymInt, sympy.Expr)) or not isinstance(
            end, (int, torch.SymInt, sympy.Expr)
        ):
            return
        start, stop = self.static_extent(begin), self.static_extent(end)
        if start is not None and stop is not None:
            self.tile_intervals[self.offsets[bid]] = (start, stop)

    def _native_tile_bounds(self, block: int) -> bool:
        """All tile offsets, padded lanes, and remaining distances fit Int32."""
        interval = self.tile_intervals.get(self.offsets[block])
        width = self.df.resolved_block_size(block)
        if interval is None or not isinstance(width, int):
            return False
        lo, hi = interval
        return -(2**31) <= lo <= hi <= 2**31 - width and hi - lo < 2**31

    def tile_lane_predicate(self, block: int) -> Callable[[str], str]:
        """Capture the lexical tile: inner loops may reuse its registered block ID."""
        offset, end = self.offsets[block], self.bounds[block]
        if self._native_tile_bounds(block):
            return lambda coord: f"(({offset}) + ({coord}) < ({end}))"
        # A padded lane may overflow even Int64 near the signed limit.
        wide = f"cutlass.Int64({offset})"

        def predicate(coord: str) -> str:
            lane = f"cutlass.Int64({coord})"
            return f"(({wide}) <= {2**63 - 1} - ({lane}) and ({wide}) + ({lane}) < ({end}))"

        return predicate

    def whole_tile_width(self, block: int) -> int | None:
        """The width of the tiles of ``block`` when none of them is partial: its loop
        steps by the tile over a static interval that the tile divides."""
        interval = self.tile_intervals.get(self.offsets[block])
        width = self.df.resolved_block_size(block)
        if interval is None or not isinstance(width, int):
            return None
        return None if (interval[1] - interval[0]) % width else width

    def tile_live_extent(self, block: int, capacity: int) -> str:
        if self.whole_tile_width(block) == capacity:
            return str(capacity)
        offset, end = self.offsets[block], self.bounds[block]
        if self._native_tile_bounds(block):
            return f"min({capacity}, ({end}) - ({offset}))"
        # Clamp the end to [offset, saturating_add(offset, capacity)]
        # before subtraction: a signed interval can span more than INT64_MAX.
        lo, hi = f"cutlass.Int64({offset})", f"cutlass.Int64({end})"
        limit = f"(min({lo}, {2**63 - 1 - capacity}) + {capacity})"
        return f"(max({lo}, min({hi}, {limit})) - {lo})"

    def static_extent(self, value: object) -> int | None:
        if isinstance(value, int):
            return value
        if isinstance(value, torch.SymInt):
            value = value._sympy_()
        assert isinstance(value, sympy.Expr)
        value = self.configured_expr(value)
        value = self.env.specialize_expr(sympy.sympify(value))
        return int(value) if value.is_number else None

    def shape(self, shape: object) -> tuple[int, ...]:
        return tuple(self.extent(x) for x in cast("tuple[object, ...]", shape))

    def sym(self, value: object, *, wide: bool = False) -> str:
        if isinstance(value, str):
            return value
        if self.checked_root and isinstance(value, torch.SymBool):
            wide |= checked_predicate_wide(self, value._sympy_())
        if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            value = value._sympy_()
        if isinstance(value, sympy.Basic):
            value = sympy.sympify(self.configured_expr(value))

            def symbol_expression(symbol: sympy.Symbol) -> str:
                if symbol in self.sym_indices:
                    scalar = self.sym_indices[symbol]
                    return f"cutlass.Int64({scalar})" if wide else scalar
                origin_info = HostFunction.current().expr_to_origin.get(symbol)
                origin = origin_info.origin if origin_info is not None else None
                if isinstance(origin, GridOrigin) and origin.block_id in self.offsets:
                    offset = self.offsets[origin.block_id]
                    # The loop counter may be narrower than the index dtype
                    # selected for this expression.
                    if wide or self.env.index_dtype == torch.int64:
                        offset = f"cutlass.Int64({offset})"
                    size = self.df.resolved_block_size(origin.block_id)
                    if isinstance(origin, TileExtentOrigin):
                        # Nested fragment loops own their lexical end. A partial
                        # tile contributes only the lanes before that end.
                        return self.tile_live_extent(
                            origin.block_id,
                            self.extent(self.env.block_sizes[origin.block_id].var),
                        )
                    if isinstance(origin, TileIdOrigin):
                        return f"({offset}) // {size}"
                    if isinstance(origin, TileEndOrigin):
                        if self._native_tile_bounds(origin.block_id):
                            return f"min(({offset}) + {size}, {self.bounds[origin.block_id]})"
                        extent = self.tile_live_extent(
                            origin.block_id,
                            self.extent(self.env.block_sizes[origin.block_id].var),
                        )
                        return f"(cutlass.Int64({offset}) + ({extent}))"
                    if type(origin) in (GridOrigin, TileBeginOrigin):
                        return offset
                scalar = self.df.literal_expr(symbol)
                return f"cutlass.Int64({scalar})" if wide else scalar

            substitutions = {
                symbol: sympy.Symbol(f"({symbol_expression(symbol)})")
                for symbol in value.free_symbols
            }
            return self.env.backend.sympy_printer_expr(value.xreplace(substitutions))
        if isinstance(value, HostTensor):
            # A tensor of the host as an operand that the computed fragment
            # prints: the placeholder that names it, under its host
            # expression and the operation of its node
            # (``host_tensor_placeholders``).
            node = value.node
            assert node is not None, value.name
            return self.df.codegen.unloaded_host_tensor_placeholder(
                cast("str", node.args[0]),
                _tracing_ops.unloaded_host_tensor_operation(node, self.graphs)
                or "a computed fragment",
            )
        return self.df.literal_expr(value)

    def host_tensor(self, node: Node) -> HostTensor:
        value = cast("torch.Tensor", node.meta["val"])
        name = self.df.tensor_arg(value, prefer_name=cast("str", node.args[0])).name
        return HostTensor(name, value, node)

    def scalar(self, value: object, *, wide: bool = False) -> str:
        if isinstance(value, Fragment):
            assert math.prod(value.shape) == 1
            return value.read(tuple("0" for _ in value.shape))
        return self.sym(value, wide=wide)

    def value_scalar(
        self,
        value: object,
        tensor_dtypes: tuple[torch.dtype, ...] = (),
        *,
        assignment_dtype: torch.dtype | None = None,
    ) -> str:
        """Render a value separately from an address or a loop header."""
        if self.checked_root and assignment_dtype is not None:
            if isinstance(value, (int, float)):
                check_literal_assignment(value, assignment_dtype)
            elif isinstance(value, torch.SymFloat):
                # A binding hint does not guard later calls; a Python float
                # kernel argument may even round before the device sees it.
                raise exc.BackendUnsupported(
                    "cute",
                    f"a checked symbolic float assignment not proved to fit {assignment_dtype}",
                )
        if self.checked_root and isinstance(value, torch.SymFloat):
            # The CuTe scalar ABI transports Python floats in Float32. A bind
            # hint cannot prove that later calls are exactly representable.
            raise exc.BackendUnsupported(
                "cute", "a checked symbolic float operand may lose precision"
            )
        wide = (
            self.checked_root
            and isinstance(value, torch.SymInt)
            and checked_scalar_wide(
                self,
                value._sympy_(),
                tensor_dtypes,
                assignment_dtype=assignment_dtype,
            )
        )
        return self.scalar(value, wide=wide)

    def host_stride(self, tensor: HostTensor, dim: int) -> str:
        # Fresh wrapper allocations have configured symbolic strides, which
        # need the fragment block-size resolver. Other host layouts must use
        # the ordinary metadata argument/specialization proof: fake stride
        # factors alone need not have a recoverable host symbol origin.
        if self.env.tensor_layout_is_symbolically_exact(tensor.value) and all(
            tensor.value.untyped_storage() != source.untyped_storage()
            for source in self.env.input_sources
        ):
            return self.sym(tensor.value.stride(dim))
        return self.df.tensor_stride(tensor.value, dim).name

    def emit(self, source: str) -> None:
        self.cg.add_statement(statement_from_string(source))

    def normalize_signed_index(self, expression: str, extent: str) -> str:
        """Widen before adding one extent to a negative Python coordinate."""
        position = self.df.new_var("fragment_wrapped_index")
        self.emit(f"{position} = cutlass.Int64({expression})")
        self.emit(
            f"if {position} < 0:\n    {position} = {position} + cutlass.Int64({extent})"
        )
        return position

    def synchronize(self) -> None:
        self.emit("cute.arch.sync_threads()")
        self.pending_local_atomics.clear()
        self.pending_barrier = False

    def flush_pending_barrier(self) -> None:
        """Close a run of batched host loads before anything else reads or
        recycles shared memory."""
        if self.pending_barrier:
            self.synchronize()

    # Targets whose fragment lowering returns a lazy recipe or a scalar and
    # emits no statement: a run of batched loads may continue across them.
    _TRANSPARENT_TARGETS = frozenset(
        {
            _tracing_ops._host_tensor,
            _tracing_ops._get_symnode,
            _tracing_ops._new_var,
            _tracing_ops._phi,
            operator.getitem,
            tile_ops.tile_begin,
            tile_ops.tile_end,
            tile_ops.tile_id,
            tile_ops.tile_index,
            view_ops.subscript,
            torch.ops.aten.sym_size.int,
            torch.ops.prims.iota.default,
            torch.ops.aten.alias.default,
            torch.ops.aten.view.dtype,
            torch.ops.aten.permute.default,
            torch.ops.aten.expand.default,
            torch.ops.aten.clone.default,
            torch.ops.aten.view.default,
            torch.ops.aten.reshape.default,
            torch.ops.aten._unsafe_view.default,
            torch.ops.aten.unsqueeze.default,
            torch.ops.aten.squeeze.default,
            torch.ops.aten.squeeze.dim,
            torch.ops.aten.squeeze.dims,
            torch.ops.aten.where.self,
            _tracing_ops._mask_to,
        }
    )

    # Targets whose fragment lowering touches no host memory beyond the
    # transparent ones: another dot, a scan, a local allocation.  Pointwise
    # and reduction lowerings join them in ``direct_store_in_order``; a host
    # load, store or atomic needs a storage proof, and everything else (a
    # nested loop or branch, inline assembly, a gather or selection) is
    # opaque to the direct lane store.
    _HOST_MEMORY_FREE_TARGETS = _TRANSPARENT_TARGETS | frozenset(
        {
            matmul_ops.dot,
            scan_ops._associative_scan,
            creation_ops.full,
            torch.ops.aten.full.default,
            torch.ops.aten.scalar_tensor.default,
            _tracing_ops._constant_tensor,
        }
    )

    def transparent_node(self, node: Node) -> bool:
        """Whether lowering *node* emits nothing (a lazy pointwise recipe, a
        view, a coordinate function or a scalar), so a pending batched-load
        barrier may stay pending across it."""
        if node in self.warp_result_nodes or node in self.local_register_nodes:
            return False
        if node.target in self._TRANSPARENT_TARGETS:
            return True
        if node.target in (
            creation_ops.full,
            torch.ops.aten.full.default,
            torch.ops.aten.scalar_tensor.default,
            _tracing_ops._constant_tensor,
        ):
            return node not in self.local_allocations
        lowering = node.meta.get("lowering")
        return (
            isinstance(lowering, PointwiseLowering)
            and not isinstance(lowering, ReductionLowering)
            and node.target is not matmul_ops.dot
            and node.target not in (memory_ops.load, memory_ops.store)
            and node not in self.lazy_opaque_producers
        )

    def batchable_host_load(self, node: Node, values: dict[Node, object]) -> bool:
        """Whether *node* is a host load the batched phase may absorb: its
        address and mask recipes read no shared memory (so no barrier is
        needed before it) and it publishes through an ordinary staged copy."""
        if (
            not self.batched_loads
            or node.target is not memory_ops.load
            or self.warp_producer_recorder is not None
            or node in self.snapshot_loads
            or not isinstance(values.get(cast("Node", node.args[0])), HostTensor)
        ):
            return False
        inputs = [
            values.get(index)
            for index in (*cast("list[object]", node.args[1]), node.args[2])
            if isinstance(index, Node)
        ]
        if any(
            isinstance(value, Fragment) and value.snapshot is not None
            for value in inputs
        ):
            return False
        return not self.referenced_buffers(inputs)

    def synchronize_local_atomics(self) -> None:
        if self.pending_local_atomics:
            self.synchronize()

    def _ownership_search(self, generator: ast.GeneratorExp) -> ast.expr:
        """Lower a mixed-axis ownership test at the consumer's coordinates."""
        (walk,) = generator.generators
        name = self.df.new_var("fragment_owned")
        self.emit(f"{name} = cutlass.Boolean(False)")
        loop = statement_from_string(
            f"for {ast.unparse(walk.target)} in {ast.unparse(walk.iter)}:\n    pass"
        )
        assert isinstance(loop, ast.For)
        loop.body.clear()
        with self.cg.set_statements(cast("list[ast.AST]", loop.body)):
            valid = self.predicate([ast.unparse(generator.elt)])
            self.emit(f"{name} = {name} | cutlass.Boolean({valid})")
        self.cg.add_statement(loop)
        return ast.Name(id=name, ctx=ast.Load())

    def predicate(self, masks: Sequence[OwnershipMask]) -> str:
        """Bound SDK short-circuit AST expansion without changing mask order.

        The CuTe preprocessor repeats the accumulated left operand in each
        short-circuit check. A flat N-way conjunction therefore expands
        exponentially even when its DAG is small. Name successive prefixes in
        this exact lexical body; each binary conjunction keeps Python/DSL
        short-circuit behavior, and no value is cached across a later mutation.
        """
        source = " and ".join(f"({render_ownership(mask)})" for mask in masks) or "True"
        expression = expr_from_string(source)
        if "any(" in source:
            search = self._ownership_search

            class LowerAny(ast.NodeTransformer):
                def visit_Call(self, node: ast.Call) -> ast.AST:
                    match node:
                        case ast.Call(
                            func=ast.Name(id="any"),
                            args=[ast.GeneratorExp() as generator],
                        ):
                            return search(generator)
                    return self.generic_visit(node)

            expression = LowerAny().visit(expression)
            source = ast.unparse(expression)
        if not isinstance(expression, ast.BoolOp):
            return source
        operands: list[ast.expr] = []

        def flatten(value: ast.expr) -> None:
            if isinstance(value, ast.BoolOp) and type(value.op) is type(expression.op):
                for child in value.values:
                    flatten(child)
            else:
                operands.append(value)

        flatten(expression)
        if len(operands) <= 3:
            return source
        operation = "and" if isinstance(expression.op, ast.And) else "or"
        current = self.df.new_var("fragment_predicate")
        self.emit(f"{current} = {ast.unparse(operands[0])}")
        for operand in operands[1:]:
            previous = current
            current = self.df.new_var("fragment_predicate")
            self.emit(f"{current} = {previous} {operation} ({ast.unparse(operand)})")
        return current

    def dtype(self, dtype: torch.dtype) -> str:
        return self.env.backend.dtype_str(dtype)

    def convert(
        self,
        expression: str,
        source: torch.dtype | None,
        dtype: torch.dtype,
        fill: bool = False,
    ) -> str:
        """``expression``, of dtype ``source``, cast to ``dtype``, as the
        pointwise lowering converts a scalar (``converted_scalar``): an
        integer or a bool becomes a float where MLIR could fold an 8-bit
        float conversion into it, and a constant of the config or a literal
        a 16-bit float, or the fp32 of a ``fill``, as a tensor holds it."""
        converted = converted_scalar(
            expr_from_string(expression), dtype, source, self.cg.device_function, fill
        )
        if converted is None:
            return self.cast(expression, dtype, source)
        return ast.unparse(converted)

    def cast(
        self, expression: str, dtype: torch.dtype, source: torch.dtype | None = None
    ) -> str:
        """``expression`` converted to ``dtype``; ``source`` is its dtype where
        the caller knows it (``dtypes.cute_cast_text``: a conversion to uint64
        goes through Int64 unless the value is known to be a float)."""
        return cute_cast_text(expression, self.dtype(dtype), source)

    def coordinate_locals(self, coordinates: tuple[str, ...]) -> tuple[str, ...]:
        """Evaluate composed scalar coordinates in their current lexical body.

        Recursively expanding a reshape or physical-stride inverse duplicates
        its incoming coordinates in every dimension. Name those pure integer
        expressions before visiting the next fragment. Do not cast them or
        reuse locals across reads, loops, branches, or shared-memory writes.
        """
        if (
            self.expression is not None
            and self.expression.body is self.cg.statements_stack[-1]
        ):
            result = tuple(self.expression.coordinate(value) for value in coordinates)
            for owner in (self.snapshot_owner, self.iteration_owner):
                if owner is not None:
                    for name, value in zip(result, coordinates, strict=True):
                        if name != value:
                            owner.aliases.setdefault(name, value)
            return result
        result = []
        for coordinate in coordinates:
            expression = expr_from_string(coordinate)
            if isinstance(expression, (ast.Name, ast.Constant)):
                result.append(coordinate)
                continue
            name = self.cg.lift(expression, prefix="fragment_coordinate").id
            for owner in (self.snapshot_owner, self.iteration_owner):
                if owner is not None:
                    owner.aliases.setdefault(name, coordinate)
            result.append(name)
        return tuple(result)

    @staticmethod
    def referenced_buffers(values: Iterable[object]) -> set[str]:
        live: set[str] = set()
        seen: set[int] = set()

        def visit(value: object) -> None:
            if id(value) in seen:
                return
            seen.add(id(value))
            if isinstance(value, Fragment):
                if value.storage is not None:
                    live.add(value.storage)
                for child in value.dependencies:
                    visit(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    visit(child)

        for value in values:
            visit(value)
        return live

    def live_buffers(self) -> set[str]:
        return self.referenced_buffers(
            [*[value for scope in self.scopes for value in scope.values()], *self.held]
        )

    @contextmanager
    def retired_loop_initials(
        self,
        node: Node,
        values: dict[Node, object],
        copied: set[Node],
        readonly: list[object],
    ) -> Generator[None, None, None]:
        """Retire last-use operands after a synchronized carry copy or header snapshot.

        Readonly captures stay pinned across every backedge, including after
        their final use within one iteration. Other parent aliases and later
        uses remain live.
        """
        assert self.scopes and self.scopes[-1] is values
        assert len(self.scope_uses) == len(self.scopes)
        uses = self.scope_uses[-1]
        assert all(source in values and node in source.users for source in copied)
        retired = {source: values[source] for source in copied if uses[source] == 1}
        for source in retired:
            values.pop(source)
        self.held.append(readonly)
        try:
            yield
        finally:
            self.held.pop()
            values.update(retired)

    def physical_shape(
        self, shape: tuple[int, ...], dtype: torch.dtype
    ) -> tuple[int, ...]:
        """The staged layout of a *shape* tile: its rows, padded by four
        32-bit words when the dense row stride is a multiple of the 32 shared
        memory banks. A warp that reads down a column (a transposed operand)
        then finds its elements in 8 banks instead of one, and the lane
        fragments of an fp32 ``mma`` in 32 (A) or 20 (B) instead of 4 or 8."""
        if not self.padded_rows or len(shape) < 2 or math.prod(shape[:-1]) <= 1:
            return shape
        row_bytes = shape[-1] * dtype.itemsize
        if row_bytes % 128 or row_bytes < 128:
            return shape
        return (*shape[:-1], shape[-1] + max(1, 16 // dtype.itemsize))

    def with_common_lengths(
        self, call: Node, merged: list[Fragment], arms: list[list[Fragment]]
    ) -> list[Fragment]:
        """The results ``merged`` of the branch ``call``, with the lengths that the
        results of both arms have (``FragmentCompiler``)."""
        return merged

    def allocate(self, value: Fragment) -> Fragment:
        physical = self.physical_shape(value.shape, value.dtype)
        count = math.prod(physical)
        live = self.live_buffers()
        available = sorted(
            (capacity, name, index)
            for index, (name, dtype, capacity) in enumerate(self.buffers)
            if name not in live and dtype == value.dtype
        )
        selected = next((item for item in available if item[0] >= count), None)
        if selected is None and available:
            selected = available[-1]
        if selected is None:
            name = self.df.new_var("fragment_buffer")
            self.buffers.append((name, value.dtype, count))
            self.smem_bytes += aligned_shared_bytes(count, value.dtype)
        else:
            capacity, name, index = selected
            # A dead allocation can be recycled even when its last user was
            # an unused atomic. Finish that lifetime before ordinary writes.
            if name in self.pending_local_atomics:
                self.synchronize_local_atomics()
            if capacity >= count:
                count = capacity
            else:
                # All allocations are declared at the root. A dead buffer can
                # grow for its next lifetime without retaining a separate size
                # class in shared memory; earlier flat indices stay valid.
                self.buffers[index] = (name, value.dtype, count)
                self.smem_bytes += aligned_shared_bytes(
                    count, value.dtype
                ) - aligned_shared_bytes(capacity, value.dtype)
        self.buffer_interference.update(
            # Existing live pairs were recorded when their later allocation
            # became live. Record only the new lifetime against its peers.
            frozenset((name, other))
            for other in live
            if other != name
        )
        return Fragment(
            value.shape,
            value.dtype,
            DenseSharedIndex(name, physical),
            True,
            (),
            name,
            value.logical_domain,
            physical_row=(
                (physical[-1] * value.dtype.itemsize, value.dtype.itemsize)
                if len(physical) >= 2
                else None
            ),
            tile_reads=frozenset(
                {
                    TileRead(
                        name,
                        0,
                        tuple(
                            math.prod(physical[i + 1 :]) * value.dtype.itemsize
                            for i in range(len(physical))
                        ),
                    )
                }
            ),
        )

    @staticmethod
    def flatten(indices: tuple[str, ...], shape: tuple[int, ...]) -> str:
        return (
            " + ".join(
                f"({index}) * {math.prod(shape[i + 1 :])}"
                for i, index in enumerate(indices)
            )
            or "0"
        )

    @staticmethod
    def coordinates(index: str, shape: tuple[int, ...]) -> tuple[str, ...]:
        return tuple(
            "0" if size == 1 else f"(({index}) // {math.prod(shape[i + 1 :])} % {size})"
            for i, size in enumerate(shape)
        )

    @classmethod
    def source_coordinates(
        cls, coords: tuple[str, ...], shape: tuple[int, ...], source: tuple[int, ...]
    ) -> tuple[str, ...]:
        """Where a tile of shape *source* holds the element that its view as *shape*
        has at *coords*.

        Each run of dims that the view splits or merges maps by itself, and the
        others pass through: ``[32, 1024]`` as ``[32, 4, 256]`` reads
        ``tile[i, j * 256 + k]``.  By way of one index for the whole tile, ``flat =
        i * 1024 + j * 256 + k`` and ``tile[flat // 1024 % 32, flat % 1024]``, a sum
        over ``k`` took more than twice as long: each load had a compare and a
        select of its own, for the sign of ``flat``.
        """
        result = ["0"] * len(source)
        dims = [i for i, size in enumerate(source) if size != 1]
        view_dims = [i for i, size in enumerate(shape) if size != 1]
        if [source[i] for i in dims] == [shape[i] for i in view_dims]:
            # Also in a tile without elements, whose index the flat form below
            # divides by 0: a dot reads from it which elements it owns.
            for dim, view_dim in zip(dims, view_dims, strict=True):
                result[dim] = coords[view_dim]
            return tuple(result)
        if 0 in source or math.prod(source) != math.prod(shape):
            return cls.coordinates(cls.flatten(coords, shape), source)
        # A run ends where the first dims of both shapes hold as many elements.
        ends, view_ends = (
            [math.prod(sizes[: i + 1]) for i in range(len(sizes))]
            for sizes in (source, shape)
        )
        for start, stop in pairwise(sorted({1, *ends} & {1, *view_ends})):
            run = [i for i in dims if start < ends[i] <= stop]
            view_run = [i for i in view_dims if start < view_ends[i] <= stop]
            index = coords[view_run[0]]
            if len(view_run) > 1:
                parts = tuple(coords[i] for i in view_run)
                index = f"({cls.flatten(parts, tuple(shape[i] for i in view_run))})"
            if len(run) == 1:
                result[run[0]] = index
                continue
            sizes = tuple(source[i] for i in run)
            for i, coord in zip(run, cls.coordinates(index, sizes), strict=True):
                result[i] = coord
        return tuple(result)

    @classmethod
    def walk_coordinates(
        cls, index: str, shape: tuple[int, ...], skew: int
    ) -> tuple[str, ...]:
        """The coordinates of step *index* of a walk over the elements of *shape*.

        The walk goes row by row. With a *skew*, each column goes that many rows
        further down than the one before it, and around at the last row: every
        element is still visited once.
        """
        coordinates = cls.coordinates(index, shape)
        if not skew:
            return coordinates
        *outer, _, column = coordinates
        rows, columns = shape[-2:]
        return (
            *outer,
            f"((({index}) // {columns} + {column} * {skew}) % {rows})",
            column,
        )

    @staticmethod
    def copy_skew(source: Fragment, target: Fragment) -> int:
        """The skew of the walk (``walk_coordinates``) in which a warp copies *source*
        to *target* in the fewest steps.

        Shared memory has 32 banks of 32-bit words and gives a warp one word of each
        in a step. Row by row, the lanes that read a transposed tile address words a
        row of the tile apart: one bank for all of them when that row is a multiple
        of 32 words.
        """
        shape = source.shape
        if len(shape) < 2 or 0 in shape or 1 in shape[-2:]:
            return 0
        if source.tile_reads is None or target.tile_reads is None:
            return 0
        tiles = source.tile_reads | target.tile_reads

        def position(lane: int, skew: int) -> tuple[int, ...]:
            rest, coordinates = lane, []
            for size in reversed(shape):
                coordinates.append(rest % size)
                rest //= size
            coordinates[1] = (lane // shape[-1] + coordinates[0] * skew) % shape[-2]
            return tuple(reversed(coordinates))

        def steps(skew: int) -> int:
            lanes = [position(lane, skew) for lane in range(min(32, math.prod(shape)))]
            total = 0
            for tile in tiles:
                banks: dict[int, set[int]] = {}
                for lane in lanes:
                    offsets = zip(lane, tile.strides, strict=True)
                    word = (tile.start + sum(at * by for at, by in offsets)) // 4
                    banks.setdefault(word % 32, set()).add(word)
                total += max(map(len, banks.values()))
            return total

        return min((0, 1, 2, 4, 8, 16), key=steps)

    def elements(
        self,
        shape: tuple[int, ...],
        body: Callable[[tuple[str, ...]], None],
        *,
        threads_per_element: int = 1,
        warp_owned: bool = False,
        synchronize: bool = True,
        register_owned: bool = False,
        iteration_local: bool = False,
        batched: bool = False,
        skew: int = 0,
    ) -> None:
        assert not iteration_local or (len(shape) == 1 and not warp_owned)
        # Any phase but a batched host load may read or recycle shared
        # memory: publish the pending batched loads first.
        if not batched:
            self.flush_pending_barrier()
        register_owned = register_owned or (
            shape in self.snapshot_shapes
            and not warp_owned
            and threads_per_element == 1
        )
        if self.block_volume is not None and (register_owned or self.unrolled_loops):
            raise exc.InvalidConfig(
                "a shared launch requires ordinary fragment element ownership"
            )
        assert not skew or not (register_owned or warp_owned)
        if register_owned:
            assert not warp_owned and threads_per_element == 1
            slots = (math.prod(shape) + self.threads - 1) // self.threads
            assert 0 < slots <= MAX_SLOTS
            slot = self.df.new_var("fragment_register_slot")
            index = self.df.new_var("fragment_register_index")
            loop = cast(
                "ast.For",
                statement_from_string(
                    f"for {slot} in cutlass.range_constexpr({slots}):\n    pass"
                ),
            )
            loop.body.clear()
            prior = self.local_register_slot
            self.local_register_slot = slot
            try:
                with self.cg.set_statements(cast("list[ast.AST]", loop.body)):
                    self.emit(f"{index} = {self.thread} + {slot} * {self.threads}")
                    branch = cast(
                        "ast.If",
                        statement_from_string(
                            f"if {index} < {math.prod(shape)}:\n    pass"
                        ),
                    )
                    branch.body.clear()
                    with (
                        self.cg.set_statements(cast("list[ast.AST]", branch.body)),
                        self.snapshot_scope(index, slot, math.prod(shape)),
                        self.iteration_scope(index, math.prod(shape))
                        if iteration_local
                        else nullcontext(),
                    ):
                        body(self.coordinates(index, shape))
                    self.cg.add_statement(branch)
            finally:
                self.local_register_slot = prior
            self.cg.add_statement(loop)
            if synchronize:
                self.synchronize()
            return
        if warp_owned:
            assert threads_per_element == 1
            threads_per_element = 32
        assert threads_per_element in (1, 32)
        assert self.threads % threads_per_element == 0
        count = math.prod(shape)
        slots = -(-count // self.threads)
        if (
            self.unrolled_loops
            and threads_per_element == 1
            and not iteration_local
            and self.warp_producer_recorder is None
            and 0 < slots <= UNROLLED_SLOTS
        ):
            # A constexpr walk over the thread's slots: every global load of
            # the phase is issued before the first shared store consumes one,
            # where the rolled loop serialized one round trip per slot.
            slot = self.df.new_var("fragment_slot")
            index = self.df.new_var("fragment_index")
            loop = statement_from_string(
                f"for {slot} in cutlass.range_constexpr({slots}):\n    pass"
            )
            assert isinstance(loop, ast.For)
            loop.body.clear()
            with self.cg.set_statements(cast("list[ast.AST]", loop.body)):
                self.emit(f"{index} = {self.thread} + {slot} * {self.threads}")
                if count % self.threads:
                    branch = statement_from_string(f"if {index} < {count}:\n    pass")
                    assert isinstance(branch, ast.If)
                    branch.body.clear()
                    with self.cg.set_statements(cast("list[ast.AST]", branch.body)):
                        body(self.walk_coordinates(index, shape, skew))
                    self.cg.add_statement(branch)
                else:
                    body(self.walk_coordinates(index, shape, skew))
            self.cg.add_statement(loop)
            if synchronize:
                self.synchronize()
            return
        index = self.df.new_var("fragment_index")
        start = (
            self.thread
            if threads_per_element == 1
            else f"{self.thread} // {threads_per_element}"
        )
        if self.block_volume is None:
            stride = str(self.threads // threads_per_element)
        elif threads_per_element == 1:
            stride = self.block_volume
        else:
            # The launcher verifies the final shared CTA contains complete warps.
            self.df.cute_state.lanes.shared_fragment_uses_warps = True
            stride = f"({self.block_volume} // {threads_per_element})"
        loop = statement_from_string(
            f"for {index} in range({start}, {math.prod(shape)}, {stride}):\n    pass"
        )
        assert isinstance(loop, ast.For)
        loop.body.clear()
        with self.cg.set_statements(cast("list[ast.AST]", loop.body)):
            if warp_owned:
                branch = cast(
                    "ast.If",
                    statement_from_string(f"if {self.thread} % 32 == 0:\n    pass"),
                )
                branch.body.clear()
                with self.cg.set_statements(cast("list[ast.AST]", branch.body)):
                    body(self.coordinates(index, shape))
                self.cg.add_statement(branch)
            else:
                with (
                    self.iteration_scope(index, math.prod(shape))
                    if iteration_local
                    else nullcontext()
                ):
                    body(self.walk_coordinates(index, shape, skew))
        self.cg.add_statement(loop)
        if synchronize:
            self.synchronize()

    def copy(
        self,
        source: Fragment,
        target: Fragment,
        *,
        threads_per_element: int = 1,
        batched: bool = False,
    ) -> None:
        assert source.shape == target.shape

        def write(indices: tuple[str, ...]) -> None:
            # Cooperative producers execute in every participating lane; only
            # their leader writes the resulting shared element.
            value = self.cast(source.read(indices), target.dtype)
            store = f"{target.read(indices)} = {value}"
            if threads_per_element != 1:
                store = f"if {self.thread} % {threads_per_element} == 0:\n    {store}"
            self.emit(store)

        # Which lane writes an element matters to nobody, except where a register
        # snapshot or a warp's producer goes on from what its own lanes wrote.
        any_lane = (
            threads_per_element == 1
            and source.shape not in self.snapshot_shapes
            and self.warp_producer_recorder is None
        )
        statements = self.cg.statements_stack[-1]
        start = len(statements)
        self.elements(
            source.shape,
            write,
            threads_per_element=threads_per_element,
            synchronize=not batched,
            batched=batched,
            skew=self.copy_skew(source, target) if any_lane else 0,
        )
        if self.warp_producer_recorder is not None:
            self.warp_producer_recorder.copy(
                statements[start:], source, target, threads_per_element
            )

    def materialize(
        self,
        value: Fragment,
        *,
        copy: bool = False,
        threads_per_element: int = 1,
        batched: bool = False,
    ) -> Fragment:
        if value.resident and not copy:
            return value
        self.held.append(value)
        result = self.allocate(value)
        self.copy(
            value, result, threads_per_element=threads_per_element, batched=batched
        )
        self.held.pop()
        return result

    def logical_axis_extent(self, fake: torch.Tensor, dim: int, capacity: int) -> str:
        """Use logical bounds for arithmetic over a padded local allocation."""
        bid = self.env.resolve_block_id(fake.shape[dim])
        extent = str(capacity)
        if bid is not None:
            if bid in self.offsets:
                extent = self.tile_live_extent(bid, capacity)
            elif self.env.block_sizes[bid].reduction:
                extent = f"min({extent}, {self.sym(self.env.block_sizes[bid].numel)})"
        return extent
