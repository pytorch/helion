from __future__ import annotations

import ast
import collections
import dataclasses
import enum
from itertools import pairwise
from itertools import starmap
import logging
import math
import operator
import threading
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import Literal
from typing import NamedTuple
from typing import cast

import sympy
from sympy.core.relational import Relational
import torch
from torch._inductor.utils import triton_type
from torch._prims_common import compute_required_storage_length
from torch._prims_common import is_integer_dtype
from torch.fx.experimental import proxy_tensor
import torch.utils._pytree as pytree
from torch.utils._sympy.functions import Max
from torch.utils._sympy.functions import Min
from torch.utils._sympy.functions import Where

from .. import exc
from .._compat import block_ptr_offsets_must_fit_int32
from .._compat import fp8_block_ptr_padding_broken
from .._compat import get_tensor_descriptor_fn_name
from .._compat import is_hip
from .._compat import tensor_descriptor_supports_dtype
from .._utils import next_power_of_2
from .ast_extension import ExtendedAST
from .ast_extension import expr_from_string
from .compile_environment import CUDA_TENSOR_DESCRIPTOR_MAX_BLOCK_SIZE
from .compile_environment import CompileEnvironment
from .compile_environment import FixedBlockSizeSource
from .compile_environment import LoopSpecBlockSizeSource
from .compile_environment import _symint_expr
from .compile_environment import _to_sympy
from .compile_environment import warning
from .device_function import DeviceFunction
from .device_function import substitute_configured_block_sizes
from .dtype_utils import cast_ast
from .dtype_utils import wrapped_integer
from .host_function import HostFunction
from .host_function import SymbolOrigin
from .loop_dependency_checker import RESTORES_ITSELF_META
from .loop_dependency_checker import memory_write_target
from .tensor_utils import PADDED_VIEWS
from .tensor_utils import broadcast_length
from .tensor_utils import logical_bounds
from .tensor_utils import logical_shape
from .tensor_utils import reduction_axes
from .tensor_utils import view_axis_positions
from .utils import compute_slice_size
from .utils import dim_subscripts
from .utils import normalize_slice
from .utils import refuse_bool_index_entry
from .variable_origin import BlockSizeOrigin
from .variable_origin import BlockSizeValueOrigin
from .variable_origin import CollectionLengthOrigin
from .variable_origin import GridOrigin
from .variable_origin import Origin
from .variable_origin import ReductionDimensionOrigin
from .variable_origin import TensorSizeOrigin
from .variable_origin import TileBeginOrigin
from .variable_origin import TileCountOrigin
from .variable_origin import TileEndOrigin
from .variable_origin import TileExtentOrigin
from .variable_origin import TileIdOrigin

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..runtime.config import Config
    from ..runtime.config import IndexingLiteral
    from .compile_environment import BlockSizeInfo
    from .device_function import TensorDescriptorArg
    from .device_ir import GraphInfo
    from .generate_ast import GenerateAST
    from .inductor_lowering import CodegenState
    from .tile_dispatch import TileStrategyDispatch

    SymIntLike = torch.SymInt | int
    ShapeLike = Sequence[SymIntLike]


log = logging.getLogger(__name__)
_warned_block_ptr_fallback = False


def _symbol_origin(index: object) -> Origin | None:
    """The origin of an index that is one symbol, else ``None``."""
    symbol = _symint_expr(index) if isinstance(index, torch.SymInt) else index
    if not isinstance(symbol, sympy.Symbol):
        return None
    origin = HostFunction.current().expr_to_origin.get(symbol)
    return None if origin is None else origin.origin


def _block_size_origin(index: object) -> BlockSizeOrigin | None:
    origin = _symbol_origin(index)
    return origin if isinstance(origin, BlockSizeOrigin) else None


def is_block_size_index(index: object) -> bool:
    """Whether an index denotes a tile extent rather than a scalar coordinate."""
    return isinstance(index, torch.SymInt) and _block_size_origin(index) is not None


def _index_width(block: int) -> sympy.Expr:
    info = CompileEnvironment.current().block_sizes[block]
    source = info.block_size_source
    if isinstance(source, FixedBlockSizeSource) and isinstance(source.value, int):
        return sympy.Integer(source.value)
    return info.symbol()


def _index_branch(node: ast.If, child: ExtendedAST) -> Relational | None:
    """A direct integer test required to enter this arm, if known."""
    from .type_info import SymBoolType
    from .type_info import SymIntType

    if child not in node.body and child not in node.orelse:
        return None
    assert isinstance(node.test, ExtendedAST)
    test = node.test._type_info
    if isinstance(test, SymIntType):
        expr = sympy.Ne(test.value.node._expr, 0)
    elif isinstance(test, SymBoolType):
        expr = test.value.node._expr
    else:
        return None
    if not isinstance(expr, Relational) or not all(
        isinstance(arg, sympy.Integer)
        or (isinstance(arg, sympy.Symbol) and arg.assumptions0.get("integer"))
        for arg in expr.args
    ):
        return None
    return expr if child in node.body else expr.negated


def _index_loop_sizes(node: ast.For) -> Iterator[tuple[int, sympy.Expr]]:
    """The signed extents the host can read, positive for a nonempty loop."""
    from .device_ir import _traced_expr
    from .type_info import GridIndexType
    from .type_info import IterType
    from .type_info import SequenceType
    from .type_info import TileIndexType

    env = CompileEnvironment.current()
    host = HostFunction.current()
    assert isinstance(node.iter, ExtendedAST)
    iterator = node.iter._type_info
    if not isinstance(iterator, IterType):
        return
    inner = iterator.inner
    axes = inner.unpack() if isinstance(inner, SequenceType) else [inner]
    for axis in axes:
        if not isinstance(axis, (GridIndexType, TileIndexType)):
            continue
        block = axis.block_id
        starts = env.loop_starts.get(block)
        # A registered width can belong to loops with different bounds.
        if not starts or len(starts) != 1:
            continue
        _, step = starts[0]
        size = _traced_expr(env.block_sizes[block].size)
        if (
            isinstance(step, int)
            and step != 0
            and size is not None
            and host.is_host_scalar_expr(size)
        ):
            yield block, size if step > 0 else -size


def _block_size_index_reach() -> tuple[sympy.Expr, ...]:
    """Sizes that must be positive for this access to execute.

    Count only enclosing loop bodies. A load computing a loop bound or an
    if's test executes even when the body does not. Unknown bounds and
    predicates leave the check in force.
    """
    env = CompileEnvironment.current()
    host = HostFunction.current()
    sizes: dict[int, sympy.Expr] = {}
    guards: list[sympy.Expr] = []
    after_first: set[int] = set()
    for node, child in pairwise(ExtendedAST.current()):
        if isinstance(node, ast.For) and child in node.body:
            sizes.update(_index_loop_sizes(node))
        if not isinstance(node, ast.If):
            continue
        expr = _index_branch(node, child)
        if expr is None:
            continue
        # A host comparison like width < n is another positive size,
        # n - width. For width <= n the size is n - width + 1.
        if all(
            host.is_host_scalar_expr(s) or _block_size_origin(s) is not None
            for s in expr.free_symbols
        ):
            if isinstance(expr, (sympy.Eq, sympy.Ne)):
                # The operands are integers. Their squared difference
                # is positive exactly when the operands differ. Keep
                # this in host integer arithmetic, like loop sizes.
                delta = sympy.Add(expr.lhs, sympy.Mul(-1, expr.rhs))
                distance = sympy.Pow(delta, 2)
                guards.append(
                    distance
                    if isinstance(expr, sympy.Ne)
                    else sympy.Add(1, sympy.Mul(-1, distance))
                )
            elif isinstance(expr, (sympy.Gt, sympy.Ge, sympy.Lt, sympy.Le)):
                inclusive = int(isinstance(expr, (sympy.Ge, sympy.Le)))
                guards.append(sympy.Add(expr.gts, sympy.Mul(-1, expr.lts), inclusive))
            continue
        # If a direct comparison excludes the only tile, this arm
        # requires a second tile. Never extrapolate to later tiles.
        for symbol in expr.free_symbols:
            origin = _symbol_origin(symbol)
            if not isinstance(origin, GridOrigin) or origin.block_id not in sizes:
                continue
            block = origin.block_id
            begin, _ = env.loop_starts[block][0]
            if type(begin) is not int:
                continue
            if isinstance(origin, TileBeginOrigin):
                only = sympy.Integer(begin)
            elif isinstance(origin, TileEndOrigin):
                only = sympy.Add(sizes[block], begin)
            elif isinstance(origin, TileIdOrigin) and begin == 0:
                only = sympy.Integer(0)
            elif isinstance(origin, TileCountOrigin):
                only = sympy.Integer(1)
            else:
                continue
            values: dict[sympy.Basic, sympy.Basic] = {symbol: only}
            width = env.block_sizes[block].symbol()
            if width in expr.free_symbols:
                # Even before configuration, a tile width is positive.
                # In particular the first zero-based begin is below it.
                values[width] = sympy.Dummy(integer=True, positive=True)
            if expr.xreplace(values) is sympy.false:
                after_first.add(block)
    for block in after_first:
        sizes[block] = sympy.Add(sizes[block], -_index_width(block))
    return (*sizes.values(), *guards)


def record_block_size_indices(index: list[object], shape: torch.Size) -> None:
    """An explicit width selects one element, which must exist.

    Record it before the tile itself becomes indistinguishable from a
    block size, and before a fixed width becomes a plain integer.
    """
    env = CompileEnvironment.current()
    for dim, key in dim_subscripts(len(shape), index):
        if (
            # Leave excess dimensions to the operation's rank diagnostic.
            not 0 <= dim < len(shape)
            or not isinstance(key, torch.SymInt)
            or (origin := _block_size_origin(key)) is None
        ):
            continue
        width = _index_width(origin.block_id)
        extent = _to_sympy(shape[dim])
        fixed = width.is_number and extent.is_number
        if fixed and int(width) < int(extent):
            continue
        reached = _block_size_index_reach()
        if any(size.is_number and int(size) <= 0 for size in reached):
            continue
        if fixed and all(size.is_number for size in reached):
            raise exc.TypeInferenceError(
                f"tile.block_size index {width} is outside dimension {dim} of size {extent}"
            )
        env.block_size_indices[origin.block_id, extent, reached] = None


def scalar_block_size_index(index: torch.SymInt) -> int | torch.SymInt:
    """Disambiguate a size used as an index before tiles become sizes.

    FX interns symbolic arguments by SymNode. Give a configurable width a
    separate scalar symbol only here, retaining the original symbol for
    shapes and for the tile's own entry in the same subscript.
    """
    origin = _block_size_origin(index)
    if origin is None:
        return index
    env = CompileEnvironment.current()
    source = env.block_sizes[origin.block_id].block_size_source
    if isinstance(source, FixedBlockSizeSource) and isinstance(source.value, int):
        return source.value
    value = env.cached_create_unbacked_symint(
        ("block_size_index", origin.block_id), env.size_hint(index)
    )
    HostFunction.current().expr_to_origin[value._sympy_()] = SymbolOrigin(
        BlockSizeValueOrigin(origin.block_id)
    )
    return value


def block_scalar_origin(index: object) -> GridOrigin | None:
    """The origin of a scalar index that is one symbol of a loop's block.

    A SymInt subscript entry is one of three things:

    - the block's own size symbol (``is_block_size_index``): the tile.
      It spans the tile's elements and
      adds a dim to the value.
    - another symbol of a block, whose origin this returns: ``tile.begin``
      (``TileBeginOrigin``), ``tile.end``, ``tile.id``, ``tile.count``, a
      tile's extent, or an ``hl.grid`` index (``GridOrigin`` itself).  It is
      a scalar: it selects one element and adds no dim.  Only ``tile.begin``
      and a grid index name an element of the block's current tile.
    - any other scalar, which belongs to no block: a kernel argument, a
      size, an expression such as ``tile.begin + 1``.

    ``CompileEnvironment.get_block_id``, ``resolve_block_id`` and
    ``subscript_tile_info`` name the block of the first two kinds alike, so
    "has a block" does not say "is a tile": a caller that means the tile asks
    ``is_block_size_index``, or ``is_tile_subscript`` of an FX entry.
    """
    origin = _symbol_origin(index)
    return origin if isinstance(origin, GridOrigin) else None


def unit_tile_scalar_origin(index: object) -> GridOrigin | None:
    """The origin of a scalar that names the one element of a tile of one
    element: an ``hl.grid`` index, ``tile.begin`` or ``tile.id``.  ``None``
    for every other index (``tile.end`` and ``tile.count`` among them).

    A grid block has one element by construction.  Whether a tile has is the
    caller's question: a block size fixed to one, or the config's.
    """
    origin = block_scalar_origin(index)
    if type(origin) in (GridOrigin, TileBeginOrigin, TileIdOrigin):
        return origin
    return None


# The symbols that are never negative whatever the kernel is called with: a
# block size, a tile's count and extent, and the sizes of tensors and
# collections.  A loop's coordinates are not among them: see
# ``_loop_starts_below_zero``.
_NONNEGATIVE_ORIGINS = (
    BlockSizeValueOrigin,
    ReductionDimensionOrigin,
    TensorSizeOrigin,
    CollectionLengthOrigin,
    TileCountOrigin,
    TileExtentOrigin,
)


def _loop_starts_below_zero(block_id: int, asked: frozenset[int]) -> bool:
    """Whether a loop over ``block_id`` may start below 0, as far as the
    compiler knows: then its coordinates (``tile.begin``, ``tile.end``,
    ``tile.id``, a grid index) may be negative.

    ``hl.tile`` and ``hl.grid`` take a begin of either sign
    (``hl.grid(-4, 0)``, an int argument), and the coordinates start there.
    Every loop over the block has to start at a begin that is proven
    non-negative (no begin, a literal, an expression that
    ``_may_be_negative`` settles: the coordinates of an outer loop count)
    and, for an ``hl.grid``, step by a positive literal.  A loaded bound and
    a block whose loops left no record are not proven.

    ``asked`` holds the blocks whose answer is being worked out.  A block
    that one registered block size gives to a loop and to a loop inside it
    (``hl.tile(outer.begin, outer.end, block_size=size)``) asks itself: the
    inner begin is an outer coordinate, non-negative where the outer loop's
    is.
    """
    if block_id in asked:
        return False
    loops = CompileEnvironment.current().loop_starts.get(block_id)
    if not loops:
        return True
    asked = asked | {block_id}
    for begin, step in loops:
        if isinstance(begin, torch.SymInt):
            expr = _symint_expr(begin)
            if expr is None or _may_be_negative(expr, asked):
                return True
        elif isinstance(begin, bool) or not isinstance(begin, int) or begin < 0:
            return True
        if isinstance(step, bool) or not isinstance(step, int) or step < 1:
            return True
    return False


def tile_id_expr(begin: str, block_size: str, block_id: int) -> str:
    """``tile.id`` of the current tile of ``block_id`` as device code:
    ``tile.begin // block size``, floored as Python floors it.

    A backend whose integer quotient rounds toward zero
    (``Backend.integer_quotient_truncates``) has the floor for a
    ``tile.begin`` that is not negative.  Where the loop may start below 0
    (``_loop_starts_below_zero``) the begin is first taken down to its
    multiple of the block size, which either rounding divides exactly.  What
    is taken off is ``(begin - begin // size * size + size) % size``: the
    quotient's own remainder, which is negative where the quotient was
    rounded toward zero, brought into ``[0, size)``.  (Spelled with ``//``
    rather than ``begin % size``: in Triton's interpreter the begin of a
    loop inside another is a Python int, which no ``%`` takes with a
    ``constexpr`` on its right.)
    """
    if (
        CompileEnvironment.current().backend.integer_quotient_truncates
        and _loop_starts_below_zero(block_id, frozenset())
    ):
        remainder = f"{begin} - {begin} // {block_size} * {block_size}"
        below = f"({remainder} + {block_size}) % {block_size}"
        return f"({begin} - {below}) // {block_size}"
    return f"{begin} // {block_size}"


def _may_be_negative(expr: sympy.Expr, asked: frozenset[int]) -> bool:
    """Whether ``expr`` can be negative when the kernel runs, as far as the
    compiler knows: it is not, where the environment proves it non-negative
    (``known_nonnegative``) or where it is non-negative once its symbols
    that are never negative are (``_NONNEGATIVE_ORIGINS``, and the
    coordinates of a loop that starts at 0 or above)."""
    if CompileEnvironment.current().known_nonnegative(expr):
        return False
    origins = HostFunction.current().expr_to_origin
    nonnegative = {}
    for symbol in expr.free_symbols:
        info = origins.get(symbol)
        if info is None:
            continue
        origin = info.origin
        if isinstance(origin, _NONNEGATIVE_ORIGINS) or (
            isinstance(origin, GridOrigin)
            and not _loop_starts_below_zero(origin.block_id, asked)
        ):
            nonnegative[symbol] = sympy.Symbol(
                f"{symbol}_nonnegative", integer=True, nonnegative=True
            )
    if not nonnegative:
        return True
    replaced = expr.xreplace(nonnegative)
    return replaced.is_nonnegative is not True  # pyrefly: ignore[missing-attribute]


def scalar_index_may_be_negative(index: torch.SymInt) -> bool:
    """Whether a scalar index that is a symbolic integer can be negative when
    the kernel runs, as far as the compiler knows.

    A Python int counts a negative index from the end of its dim, so such an
    entry gets a select in the device code (``scalar_index_from_the_end``).
    Two kinds of scalar need none:

    - a value the environment proves non-negative (``known_nonnegative``);
    - an expression that is non-negative once the symbols in it that are
      never negative are: sizes, a tile's count and extent, and the
      coordinates of a loop that starts at 0 or above (``tile.begin``,
      ``tile.end``, ``tile.id``, a grid index: ``tile.begin + 1`` of such a
      loop needs no select, ``tile.begin - 1`` gets one).

    Any other scalar gets the select: an int argument, a host statement's
    arithmetic on one (``i - 1``, ``tile.id // heads``), a tunable, and the
    coordinates of a loop whose begin is not proven non-negative
    (``for i in hl.grid(-4, 0)``, ``hl.tile(begin, end)`` of int
    arguments), with the expressions made of them.
    """
    expr = _symint_expr(index)
    if expr is None:
        return False
    return _may_be_negative(expr, frozenset())


def scalar_index_from_the_end(
    state: CodegenState,
    index: torch.SymInt,
    value: str,
    size: int | torch.SymInt,
    operand_type: str | None = None,
    *,
    statement: bool = True,
) -> str:
    """``value``, the device expression of a scalar index that is a symbolic
    integer, counted from the end of its dim of ``size`` elements where it is
    negative, as a Python int in that place is.

    Only an index inside ``[-size, 0)`` changes.  PyTorch raises for one
    outside ``[-size, size)``; the device code uses it as it is, on either
    side, as it uses an index tensor's elements (``KNOWN_GAPS.md``,
    ``index-tensor-out-of-bounds``).  A scalar that is never negative keeps
    its expression (``scalar_index_may_be_negative``).

    ``operand_type`` is the text of the backend's index type, for a backend
    whose select takes two operands of one type alone: the index and the
    size are converted to it first.  The CuTe DSL refuses a conditional
    expression whose branches differ in type, and a loop's coordinate is an
    ``Int32`` there where a size that is not static is an ``Int64``.

    The select is a statement of the device code and its name is returned.
    With ``statement=False`` nothing is written and the select's expression
    is returned, for a caller whose readers may drop the index: a statement
    that nothing reads would stay in the code, and with it every statement
    that only the select reads.
    """
    if not scalar_index_may_be_negative(index):
        return value
    size_text = state.device_function.literal_expr(size)
    if operand_type is not None:
        value = f"{operand_type}({value})"
        size_text = f"{operand_type}({size_text})"
    name = (
        state.codegen.lift(expr_from_string(value), prefix="index").id
        if statement
        else f"({value})"
    )
    backend = CompileEnvironment.current().backend
    from_the_end = f"{name} + {size_text}"
    select = backend.where_expr(
        f"{name} < 0",
        backend.where_expr(f"{from_the_end} < 0", name, from_the_end),
        name,
    )
    if not statement:
        return select
    return state.codegen.lift(expr_from_string(select), prefix="index").id


def is_tile_subscript(subscript: object) -> bool:
    """Whether a subscript entry, an FX node, is the tile of its block: the
    block's size symbol (``is_block_size_index``), or ``tile.index`` plus an
    offset (``tile_with_offset``).

    ``subscript_tile_info``, ``CompileEnvironment.get_block_id`` and
    ``resolve_block_id`` also name the block of a scalar taken from a tile
    (``block_scalar_origin``), which selects one element and is no dim of
    the value: a caller that means the tile asks this.
    """
    return isinstance(subscript, torch.fx.Node) and (
        "tile_with_offset" in subscript.meta
        or is_block_size_index(subscript.meta.get("val"))
    )


def is_scalar_subscript(subscript: object) -> bool:
    """Whether a subscript entry, an FX node or a bare integer, is a scalar
    index, which selects one element and adds no dim to the value: an
    integer, a 0-d index tensor, or a SymInt that is not the tile of its
    block (``is_block_size_index``): a scalar of a block
    (``block_scalar_origin``: ``tile.begin``, ``tile.id``, a grid index) or
    of none (a kernel argument)."""
    value = (
        subscript.meta.get("val") if isinstance(subscript, torch.fx.Node) else subscript
    )
    return (
        isinstance(value, int)
        or (isinstance(value, torch.SymInt) and not is_block_size_index(value))
        or (isinstance(value, torch.Tensor) and value.ndim == 0)
    )


class TileWithOffsetInfo(NamedTuple):
    block_id: int
    offset: int | torch.SymInt
    block_size: int | torch.SymInt | None = None
    # An epilogue-subtile piece's offset within its tile, which its loop-end
    # mask compares, where ``offset`` also includes the store's own offset
    # (``tile.index + k``); None when that is ``offset``.
    mask_offset: int | torch.SymInt | None = None

    def resolved_block_size_var(self, env: CompileEnvironment) -> int | torch.SymInt:
        """Return block_size if set, otherwise fall back to the env block_size var."""
        return (
            self.block_size
            if self.block_size is not None
            else env.block_sizes[env.canonical_block_id(self.block_id)].var
        )


class _ContiguousIntegerTensorIndex(NamedTuple):
    """A one-dimensional step-one iota translated by scalar terms."""

    extent: int | torch.SymInt
    # That of the iota itself: an int64 index can be an int32 iota that is widened.
    iota_dtype: torch.dtype
    base_terms: tuple[tuple[int, object], ...]
    # For each term, the dtype of the index vector that the term is added to
    # or subtracted from. PyTorch computes in it: a 0-d tensor does not widen
    # a vector of its category, so a wider scalar wraps, and narrower scalars
    # do not wrap among themselves.
    term_dtypes: tuple[torch.dtype, ...]
    # The addition or subtraction of each term.
    term_nodes: tuple[torch.fx.Node, ...]


def subscript_tile_info(
    env: CompileEnvironment, subscript: object
) -> TileWithOffsetInfo | None:
    """Return a subscript's tile axis and offset from its FX provenance.

    A scalar of a block (``block_scalar_origin``: ``tile.begin``, ``tile.id``,
    a grid index) is answered like the block's tile, with offset zero.
    """
    if not isinstance(subscript, torch.fx.Node):
        return None
    metadata = subscript.meta.get("tile_with_offset")
    if isinstance(metadata, dict):
        block_id = metadata.get("block_id")
        offset = metadata.get("offset", 0)
        block_size = metadata.get("block_size")
        if isinstance(block_id, int) and isinstance(offset, (int, torch.SymInt)):
            return TileWithOffsetInfo(
                block_id, offset, block_size, metadata.get("mask_offset")
            )
        return None
    block_id = env.resolve_block_id(subscript.meta.get("val"))
    if block_id is None:
        return None
    return TileWithOffsetInfo(block_id, 0)


def subscript_index_scale(
    env: CompileEnvironment, subscript: object
) -> tuple[int | None, int]:
    """``(block_id, index_scale)`` for one load/store subscript position.

    ``index_scale`` is the tile-index multiplier in the ADDRESS expression
    (``x[tile]`` -> 1, ``x[2 * tile.index]`` -> 2): the GATHER stride, distinct from
    the accessed tensor's ``.stride()`` (a layout property, already recorded as
    ``MemoryOpFact.subscript_strides``). A stride-k gather touches k sectors per
    useful sector, which no layout stride can express.

    The block-id is returned alongside because a scaled subscript loses its tile
    provenance: ``subscript_tile_info`` reads ``meta["tile_with_offset"]``, set for
    ``tile_index + const`` but not ``tile_index * const``. Walking the affine chain
    here recovers both. Non-affine forms return ``(None, 1)`` -- assume coalesced
    rather than guess a penalty.
    """
    block_id, scale, _ = subscript_index_chain(env, subscript)
    return block_id, scale


def subscript_index_chain(
    env: CompileEnvironment, subscript: object
) -> tuple[int | None, int, bool]:
    """``subscript_index_scale``'s ``(block_id, index_scale)``, and whether its
    walk met a multiplier written as an integer, 1 or less included: static
    shapes trace a multiplier the host computes as its value, so a caller that
    must answer the same at every shape asks whether one is written rather
    than what it is."""
    info = subscript_tile_info(env, subscript)
    if info is not None:
        return info.block_id, 1, False
    if not isinstance(subscript, torch.fx.Node):
        return None, 1, False
    scale = 1
    multiplied = False
    node: torch.fx.Node = subscript
    # Bounded walk down an affine chain; the idiomatic form is 1-2 links deep.
    for _ in range(8):
        target = node.target
        args = node.args
        if target is torch.ops.aten.mul.Tensor and len(args) == 2:
            factor = args[1]
            operand = args[0]
            if not isinstance(factor, int):
                # x * tile form: the int may be on either side.
                factor, operand = operand, factor
            multiplied = multiplied or isinstance(factor, int)
            if (
                isinstance(factor, int)
                and factor >= 1
                and isinstance(operand, torch.fx.Node)
            ):
                scale *= factor
                node = operand
                continue
            return None, 1, multiplied
        if target is torch.ops.aten.add.Tensor and len(args) == 2:
            offset, operand = args[1], args[0]
            if not isinstance(offset, int):
                offset, operand = operand, offset
            if isinstance(offset, int) and isinstance(operand, torch.fx.Node):
                node = operand
                continue
            return None, 1, multiplied
        # Reached the base of the chain: either a tile-provenance node or a
        # ``tile_index`` HOP whose own argument carries the provenance.
        base = subscript_tile_info(env, node)
        if base is not None:
            return base.block_id, scale, multiplied
        inner = args[0] if args else None
        if isinstance(inner, torch.fx.Node):
            base = subscript_tile_info(env, inner)
            if base is not None:
                return base.block_id, scale, multiplied
            node = inner
            continue
        return None, 1, multiplied
    return None, 1, multiplied


def exact_tile_block_ids(
    env: CompileEnvironment, subscripts: Sequence[object]
) -> tuple[int, ...] | None:
    """Return ordered tile block IDs when every subscript has zero offset."""
    block_ids: list[int] = []
    for subscript in subscripts:
        info = subscript_tile_info(env, subscript)
        if info is None or not env.known_equal(info.offset, 0):
            return None
        block_ids.append(info.block_id)
    return tuple(block_ids)


# Ops that keep a value's elements in their lanes when its shape stays: a
# view of a range in its own shape (``hl.arange(1, 6).reshape(5)``) is the
# range, and so are its copy and alias (``clone``, ``alias``), which are not
# views but keep the lanes too.
LANE_PRESERVING_OPS = frozenset(
    {
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.alias.default,
        torch.ops.aten.clone.default,
    }
)


def _literal_expand_size(node: torch.fx.Node, axis: int) -> int | None:
    """A literal target sets the length even when the backings already agree.

    Only -1 or a symbolic target can inherit a selected input length.
    """
    if node.target is not torch.ops.aten.expand.default:
        return None
    shape = node.meta.get("declared_shape", node.args[1])
    assert isinstance(shape, (tuple, list))
    size = shape[axis]
    return size if isinstance(size, int) and size > 0 else None


def _fresh_axis_source(node: torch.fx.Node) -> torch.fx.Node | None:
    """Scans and gathers produce fresh tensors with an input's shape."""
    from ..language.scan_ops import _associative_scan

    if node.target is torch.ops.aten.gather.default:
        # Each index produces one output, regardless of the size of the
        # source from which gather reads.
        index = node.args[2]
        assert isinstance(index, torch.fx.Node)
        return index
    scan = node.args[0] if node.target is operator.getitem else node
    if not isinstance(scan, torch.fx.Node) or scan.target is not _associative_scan:
        return None
    source = scan.args[1]
    if isinstance(source, (list, tuple)) and isinstance(node.args[1], int):
        source = source[node.args[1]]
    return source if isinstance(source, torch.fx.Node) else None


_Lane = tuple[torch.fx.Node, int]


class _ScanAxis(NamedTuple):
    # A live scan is short but has no tile origin. A block factory has
    # a tile origin but is wide. A live factory has hidden backing too.
    mask: sympy.Basic
    short: sympy.Basic = sympy.false
    backed: sympy.Basic = sympy.false
    # Only live tile origins clip a wide address. A short scan is
    # independent once broadcast, even beside a masked block factory.
    live: sympy.Basic = sympy.false

    def reduction_mask(self) -> sympy.Basic:
        return sympy.Or(self.mask, self.short)


class _ScanAxes:
    """Keep the width of an axis separate from its reduction mask.

    A scan stacks a fresh axis. A scan of a load still has just the live
    elements, but unlike the original load it broadcasts on a singleton
    tail. Conversely a factory can have a whole block of values and still
    carry the tile's reduction mask.
    """

    def __init__(self) -> None:
        self.sources: set[_Lane] = set()
        self.inputs: dict[_Lane, list[_Lane]] = {}
        self.leaves: dict[_Lane, _ScanAxis] = {}
        self.shared_index = False

    def tile_masks(self, result: _Lane) -> dict[_Lane, _ScanAxis]:
        """Compute the tile origins and live widths from the leaves up."""
        from ..language import _tracing_ops
        from ..language.atomic_ops import ATOMIC_OPS
        from ..language.memory_ops import load

        env = CompileEnvironment.current()
        block = env.lane_block_id(result[0].meta["val"].size(result[1]))
        masks = self.leaves.copy()

        def needs_peer(arg: _Lane) -> sympy.Basic:
            # Only an independent, non-singleton operand can supply the
            # whole axis of a sum. Test this at the pointwise operation,
            # before a load or a second scan introduces another axis.
            mask = masks[arg].reduction_mask()
            if mask is not sympy.true and env.logical_widths:
                lengths = padding_lengths(arg[0])
                if lengths and isinstance(live := lengths[arg[1]], LiveLength):
                    delta = sympy.Mul(-1, live.width)
                    singleton = sympy.Eq(
                        sympy.Add(live.expr, delta), sympy.Add(1, delta)
                    )
                    return sympy.Or(mask, singleton)
            return mask

        pending = [result]
        while pending:
            lane = pending[-1]
            node, axis = lane
            if lane in self.leaves:
                pending.pop()
                continue
            if lane not in masks:
                # A carry's back edge supplies no new mask. Its initial
                # value and any other input of the update still count.
                masks[lane] = _ScanAxis(sympy.false)
                pending.extend(
                    arg
                    for arg in self.inputs.get(lane, ())
                    if arg[1] >= 0 and arg not in masks
                )
                continue
            pending.pop()
            inherited = [
                (arg, dim)
                for arg, dim in self.inputs.get(lane, ())
                if dim >= 0
                and isinstance(value := arg.meta.get("val"), torch.Tensor)
                and env.lane_block_id(value.size(dim)) == block
            ]
            if not inherited:
                live = node.meta.get("live_axes")
                mask = _factory_uses_tile(live[axis] if live else None, node, axis)
                masks[lane] = _ScanAxis(mask)
                continue
            short = sympy.And(*(masks[arg].short for arg in inherited))
            if lane in self.sources:
                masks[lane] = _ScanAxis(sympy.false, short)
                continue
            if len(inherited) == 1:
                masks[lane] = masks[inherited[0]]
                continue
            if node.target in (torch.ops.aten.div.Tensor, torch.ops.aten.div_.Tensor):
                # A live divisor has no value in the padding.
                for arg in inherited:
                    if arg[0] is node.args[1]:
                        short = sympy.Or(
                            short, sympy.And(masks[arg].short, masks[arg].mask)
                        )
            # A live view can hide a factory's full storage. Values already
            # computed there must survive a later join with a full scan.
            backed = sympy.And(
                short, sympy.Or(*(masks[arg].backed for arg in inherited))
            )
            masked = sympy.Or(*(masks[arg].mask for arg in inherited))
            if (
                short is not sympy.true
                and node.op != "placeholder"
                and node.target not in ATOMIC_OPS
                and node.target
                not in (
                    load,
                    _tracing_ops._phi,
                    torch.ops.aten.mul.Tensor,
                    torch.ops.aten.mul_.Tensor,
                )
            ):
                # A wide independent input exposes the padding. Among
                # short inputs preserve any tile origin for later joins.
                masked = sympy.And(
                    sympy.Or(sympy.Not(short), masked),
                    *(needs_peer(arg) for arg in inherited),
                )
            live_index = sympy.And(
                masked, sympy.Or(*(masks[arg].live for arg in inherited))
            )
            masks[lane] = _ScanAxis(masked, short, backed, live_index)
        return masks


def scan_broadcasts(
    node: torch.fx.Node, axis: int
) -> Iterator[tuple[torch.fx.Node, int, bool, sympy.Basic]]:
    """Short operands of a block-wide expression and when to repeat
    their first element (a fresh scan axis) or pad them with zeros.
    """
    rank = node.meta["val"].ndim
    if (
        sum(
            isinstance(value := arg.meta.get("val"), torch.Tensor)
            and value.ndim >= rank - axis
            for arg in node.all_input_nodes
        )
        < 2
    ):
        return
    scanned = _ScanAxes()
    if not (
        isinstance(lane_extent(node, axis, selections=[], reduction_scans=scanned), str)
        and scanned.sources
        and scanned.leaves
    ):
        return
    result = node, axis
    masks = scanned.tile_masks(result)
    for arg in scanned.inputs.get(result, ()):
        if arg not in masks:
            continue
        source = masks[arg]
        expand = sympy.And(
            source.short, sympy.Not(masks[result].short), sympy.Not(source.backed)
        )
        if expand is sympy.false:
            continue
        for repeat, when in ((True, sympy.Not(source.mask)), (False, source.mask)):
            condition = sympy.And(expand, when)
            if condition is not sympy.false:
                yield arg[0], arg[1], repeat, condition


def lane_extent(
    node: object,
    dim: int,
    *,
    role: Literal["scan", "value", "index"] = "scan",
    selections: list[LiveLength] | None = None,
    reduction_scans: _ScanAxes | None = None,
    legacy_axes: list[_Lane] | None = None,
) -> int | torch.SymInt | Literal["block"] | None:
    """Recover a declared literal width or a tile's live axis.

    An operand's tile symbol alone is ambiguous. A factory declared
    with tile.block_size uses the same symbol as a load of the live tile.
    Only use that symbol when the axis comes from actual tile positions.
    """
    from ..language import _tracing_ops
    from ..language import view_ops
    from ..language.atomic_ops import ATOMIC_OPS
    from ..language.creation_ops import full
    from ..language.memory_ops import load
    from ..language.tile_ops import tile_index
    from .inductor_lowering_extra import _REDUCES_FIRST_ARGUMENT

    if not isinstance(node, torch.fx.Node):
        return None
    env = CompileEnvironment.current()
    block = env.lane_block_id(node.meta["val"].size(dim))
    pending = [(node, dim)]
    seen: set[tuple[torch.fx.Node, int]] = set()
    lengths: set[int] = set()
    block_factory = False
    tile: int | torch.SymInt | None = None
    selected: int | torch.SymInt | None = None
    while pending:
        current, axis = pending.pop()
        if (current, axis) in seen:
            continue
        seen.add((current, axis))
        value = current.meta.get("val")
        if not isinstance(value, torch.Tensor) or axis < 0:
            continue
        # A loop entry sees its initial value on the first trip and the
        # previous update thereafter. The same choice reaches the exit phi.
        choices = current.meta.get("tile_selection")
        if legacy_axes is None and choices is not None and axis in choices:
            if block is None or env.lane_block_id(value.size(axis)) != block:
                continue
            if (
                reduction_scans is not None
                and (joined := current.meta.get("scan_tile_selection", {}).get(axis))
                is not None
            ):
                reduction_scans.leaves[current, axis] = joined
                if joined.mask is not sympy.true:
                    reduction_scans.sources.add((current, axis))
                block_factory |= joined.short is not sympy.true
                continue
            choice = choices[axis]
            if role == "index":
                choice = current.meta.get("index_tile_selection", {}).get(axis, choice)
            if choice == 0:
                block_factory = True
            elif choice == 1:
                tile = value.size(axis)
                if reduction_scans is not None:
                    reduction_scans.leaves[current, axis] = _ScanAxis(
                        sympy.true, sympy.true, live=sympy.true
                    )
            elif choice is not None and selections is not None:
                selected = value.size(axis)
                selections.append(choice)
            continue
        start = len(pending)
        if current.target in (load, tile_index) or current.target in ATOMIC_OPS:
            size = value.size(axis)
            if legacy_axes is None and (
                block is None or env.lane_block_id(size) != block
            ):
                continue
            if current.target is tile_index:
                tile = size
                if legacy_axes is not None:
                    legacy_axes.append((current, axis))
                if reduction_scans is not None:
                    reduction_scans.leaves[current, axis] = _ScanAxis(
                        sympy.true, sympy.true, live=sympy.true
                    )
                continue
            index = current.args[1]
            assert isinstance(index, (tuple, list))
            positions = value_dim_positions(index)
            if len(positions) == value.ndim and is_tile_subscript(
                index[positions[axis]]
            ):
                tile = size
                if reduction_scans is not None:
                    # record_tile_load gives a matrix its padding before
                    # arithmetic. A live vector remains compact.
                    reduction_scans.leaves[current, axis] = _ScanAxis(
                        sympy.true,
                        sympy.true,
                        sympy.true if value.ndim > 1 else sympy.false,
                        live=sympy.true,
                    )
            elif (axes := load_index_axes(current)) is not None:
                for pos, destinations in axes.items():
                    entry = index[pos]
                    if isinstance(entry, torch.fx.Node) and axis in destinations:
                        pending.append((entry, destinations.index(axis)))
                if reduction_scans is not None and len(pending) > start + 1:
                    reduction_scans.shared_index = True
        elif current.target is torch.ops.prims.iota.default:
            # An expression with a whole range has a value in every
            # lane even beside a masked load. In an *index* the range
            # still takes the tile mask. Never remove that mask here.
            if block is not None and env.lane_block_id(value.size(axis)) == block:
                if role == "value":
                    return "block"
                if role == "index":
                    tile = value.size(axis)
                if role == "index" or reduction_scans is not None:
                    # The range itself still takes the index mask. A
                    # gather that consumes the range has a fresh axis.
                    block_factory |= axis in current.meta.get("full_block_axes", ())
                if reduction_scans is not None:
                    reduction_scans.leaves[current, axis] = _ScanAxis(
                        sympy.true, live=sympy.true
                    )
        elif current.target in (full, torch.ops.aten.full.default):
            shape = current.meta.get("declared_shape", current.args[0])
            if isinstance(shape, (list, tuple)) and axis < len(shape):
                size = shape[axis]
                if isinstance(size, int) and size > 1:
                    lengths.add(size)
                elif (
                    block is not None
                    and env.lane_block_id(value.size(axis)) == block
                    and "full_block_axes" in current.meta
                ):
                    live = current.meta.get("live_axes")
                    if axis in current.meta["full_block_axes"] or (
                        live and isinstance(live[axis], LiveLength)
                    ):
                        block_factory = True
                    else:
                        tile = value.size(axis)
                        if reduction_scans is not None:
                            reduction_scans.leaves[current, axis] = _ScanAxis(
                                sympy.true, sympy.true, sympy.true, live=sympy.true
                            )
        elif (capture := _captured_value(current)) is not None:
            pending.append((capture[0], axis))
            if isinstance(capture[1], torch.fx.Node):
                pending.append((capture[1], axis))
        elif (shaped_by := _fresh_axis_source(current)) is not None:
            if (
                reduction_scans is not None
                and env.lane_block_id(value.size(axis)) == block
            ):
                # A singleton in a fresh result can broadcast too.
                reduction_scans.sources.add((current, axis))
            pending.append((shaped_by, axis))
        elif (reduction := _reduction_source(current)) is not None:
            source, reduced = reduction
            rank = source.meta["val"].ndim
            if rank == value.ndim:
                if axis not in reduced:
                    pending.append((source, axis))
            else:
                surviving = [i for i in range(rank) if i not in reduced]
                if len(surviving) == value.ndim:
                    pending.append((source, surviving[axis]))
        elif current.target is _tracing_ops._phi:
            if (
                legacy_axes is None
                and block is not None
                and not env.block_sizes[block].reduction
            ):
                # A single arm cannot prove a live tile. Only use a join
                # analyzed above, where the origins of both arms are known.
                continue
            for side in current.args:
                merged = _merged_source(side)
                if isinstance(merged, torch.fx.Node):
                    pending.append((merged, axis))
        elif current.target in PADDED_VIEWS or current.target in (
            view_ops.subscript,
            _tracing_ops._mask_to,
            torch.ops.aten.permute.default,
        ):
            source = current.args[0]
            assert isinstance(source, torch.fx.Node)
            if current.target is torch.ops.aten.permute.default:
                order = current.args[1]
                assert isinstance(order, (tuple, list))
                position = order[axis]
                assert isinstance(position, int)
                pending.append((source, position % value.ndim))
            elif (size := _literal_expand_size(current, axis)) is not None:
                # Stop here for saved reduction slots too. The source
                # could have had just one lane before the expansion.
                if size > 1:
                    lengths.add(size)
            else:
                original = source.meta["val"]
                mapped = view_axis_positions(
                    current.target, original.shape, value.shape
                )
                if mapped is not None and axis in mapped:
                    pending.append((source, mapped.index(axis)))
                elif (
                    current.target is torch.ops.aten.expand.default
                    and axis in current.meta.get("full_block_axes", ())
                    and block is not None
                    and env.lane_block_id(value.size(axis)) == block
                ):
                    block_factory = True
        elif (
            isinstance(current.target, torch._ops.OpOverload)
            and torch.Tag.pointwise in current.target.tags
        ) or (
            (reduction_scans is not None or legacy_axes is not None)
            and (
                _is_lowered_pointwise(current)
                # A lowered statistic's final division gets its
                # surviving lanes from the intermediate reduction.
                or current.target in _REDUCES_FIRST_ARGUMENT
                and "_extra_args" in current.kwargs
            )
        ):
            for arg in current.all_input_nodes:
                if isinstance(source := arg.meta.get("val"), torch.Tensor):
                    pending.append((arg, axis + source.ndim - value.ndim))
        if reduction_scans is not None and len(pending) > start:
            reduction_scans.inputs[current, axis] = pending[start:]
        if legacy_axes is not None:
            # Visit index operands in subscript order, including when a
            # load feeds another index. The old broadcast took the first
            # non-unit axis after substituting the old factory sizes.
            if len(pending) == start:
                legacy_axes.append((current, axis))
            else:
                pending[start:] = reversed(pending[start:])
    if reduction_scans is not None:
        # A live input need not restrict another operand's independent
        # axis. Decide that at each operation, in _ScanAxes.tile_masks.
        return (
            "block"
            if (reduction_scans.sources or reduction_scans.shared_index)
            and block_factory
            and selected is None
            else None
        )
    # A pointwise value can use a whole factory block, including the
    # words computed from the padding of a second operand.
    if block_factory and role != "index":
        return "block"
    if tile is not None or selected is not None:
        # A full scan can give a sum its own independent axis. A plain
        # block or a product with a tile load still uses live_indices.
        if tile is not None and role == "index" and selections is not None:
            selections.clear()
        if (
            (block_factory or selected is not None)
            and role == "index"
            and env.has_scan_or_gather
            and (scan := _scan_axis(node, dim)) is not None
        ):
            # A fresh short scan broadcasts beside a full block. Only
            # a still-short result or a live tile origin clips an index.
            use = sympy.Or(scan.short, scan.live)
            if selections is not None:
                selections.clear()
            if use is sympy.false:
                return "block"
            if use is not sympy.true and selections is not None:
                selections.append(_tile_flag(use))
        return tile if tile is not None else selected
    if lengths:
        return lengths.pop() if len(lengths) == 1 else None
    return "block" if block_factory else None


def _legacy_axis_size(node: torch.fx.Node, dim: int) -> sympy.Expr:
    """Substitute the backing widths that size reads used to return."""
    lengths = node.meta.get("live_axes")
    if not lengths or not isinstance(length := lengths[dim], LiveLength):
        return _to_sympy(node.meta["val"].size(dim))
    widths = CompileEnvironment.current().logical_widths
    old = length.expr.xreplace(
        {
            s: sympy.Integer(widths[s])
            for s in length.expr.free_symbols.intersection(widths)
        }
    )
    if isinstance(old, sympy.Integer) and old > 0:
        return sympy.Integer(next_power_of_2(int(old)))
    return old


def legacy_reduction_size(node: torch.fx.Node) -> sympy.Expr | None:
    """The separate dimension this widened reduction used to allocate.

    Follow just the reduced lanes, through both arms of a join. Another
    access may have the same backing with its indices in the opposite
    order, or a different factory may have the same upper bound.
    """
    reduced = _reduction_source(node)
    if reduced is None:
        return None
    source, axes = reduced
    env = CompileEnvironment.current()
    origins: list[_Lane] = []
    for axis in axes:
        lane_extent(source, axis, legacy_axes=origins)
    for value, dim in origins:
        size = _legacy_axis_size(value, dim)
        if size == 1:
            continue
        if isinstance(size, sympy.Integer) and size <= 0:
            return None
        return size if env.get_block_id(size) is None else None
    return None


def _literal_padding(
    node: torch.fx.Node, *, ranges_only: bool = False
) -> tuple[int | None, ...] | None:
    """Logical lengths on axes materialized as power-of-two vectors."""
    from ..language.creation_ops import full

    if node.target == torch.ops.prims.iota.default:
        shape = (node.args[0],)
    elif ranges_only or CompileEnvironment.current().codegen_name != "triton":
        return None
    elif node.target in (full, torch.ops.aten.full.default):
        shape = node.meta.get("declared_shape", node.args[0])
    elif node.target is torch.ops.aten.expand.default:
        # An expanded axis has its own literal domain even if the source
        # is an unpadded singleton. Inherited axes are handled as views.
        shape = node.meta.get("declared_shape", node.args[1])
    elif node.target is torch.ops.aten.stack.default:
        values = node.args[0]
        assert isinstance(values, (tuple, list))
        axis = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
        assert isinstance(axis, int)
        shape = [1] * node.meta["val"].ndim
        shape[axis] = len(values)
    else:
        return None
    if not isinstance(shape, (tuple, list)):
        return None
    return tuple(
        n if isinstance(n, int) and n > 0 and n.bit_count() != 1 else None
        for n in shape
    )


def _reduction_source(node: torch.fx.Node) -> tuple[torch.fx.Node, set[int]] | None:
    """Find surviving axes during tracing as well as after lowering."""
    from ..language.reduce_ops import _reduce
    from .inductor_lowering import ReductionLowering

    if node.op != "call_function" or not isinstance(node.meta.get("val"), torch.Tensor):
        return None
    if isinstance(lowering := node.meta.get("lowering"), ReductionLowering):
        source = lowering.input_nodes(node)[0]
        return source, set(lowering.reduced_dims(node, source.meta["val"]))
    call = node.args[0] if node.target is operator.getitem else node
    if not isinstance(call, torch.fx.Node) or not call.args:
        return None
    if call.target is _reduce:
        source = call.args[1]
        if isinstance(source, (list, tuple)) and isinstance(node.args[1], int):
            source = source[node.args[1]]
        if not isinstance(source, torch.fx.Node):
            return None
        rank = source.meta["val"].ndim
        dim = call.args[2]
        return source, {dim % rank} if isinstance(dim, int) and rank else set(
            range(rank)
        )
    source = call.args[0]
    if not isinstance(source, torch.fx.Node) or not isinstance(
        tensor := source.meta.get("val"), torch.Tensor
    ):
        return None
    dim = call.args[1] if len(call.args) > 1 else call.kwargs.get("dim")
    reduced = reduction_axes(call.target, dim, tensor.ndim)
    return (source, reduced) if reduced is not None else None


class LiveLength(NamedTuple):
    """An axis whose logical length can differ from its allocation width."""

    expr: sympy.Expr
    width: int | sympy.Expr

    def singleton_test(self, fn: DeviceFunction) -> str:
        # A leading block constexpr can wrap the result of a nested
        # tl.where in the interpreter. Resolve it before the comparison.
        expr = substitute_configured_block_sizes(self.expr, fn.config)
        return f"({fn.sympy_expr(expr)}) == 1"

    @classmethod
    def new(cls, width: int) -> LiveLength:
        size = CompileEnvironment.current().create_unbacked_symint(hint=width)
        symbol = size._sympy_()
        assert isinstance(symbol, sympy.Symbol)
        CompileEnvironment.current().logical_widths[symbol] = width
        return cls(symbol, width)


class _TileJoin(NamedTuple):
    control: torch.fx.Node
    axis: int
    reads: list[torch.fx.Node]
    left: object
    right: object


class TileFlags(NamedTuple):
    """Combine live-tile choices at a pointwise expression feeding a join."""

    flags: Sequence[LiveLength]
    index: bool

    def codegen(self, fn: DeviceFunction) -> str:
        op = " | " if self.index else " & "
        return op.join(fn.sympy_expr(f.expr) for f in dict.fromkeys(self.flags))


def track_tile_selections(graphs: Sequence[GraphInfo]) -> None:
    """Find joins that select a full block or a live tile of the same symbol.

    The shape alone cannot distinguish them. Inspect complete graphs so
    even a loop that first creates a full block in its body can carry the
    choice. A loop's inputs break cycles while tracing its updates.
    """
    from ..language import _tracing_ops
    from ..language.atomic_ops import ATOMIC_OPS
    from ..language.memory_ops import load
    from ..language.memory_ops import store
    from .device_ir import NodeArgsGraphInfo
    from .device_ir import control_flow_child_graph_ids

    env = CompileEnvironment.current()
    # Like a scan, a gather has fresh axes, including when its result
    # reaches a reduction through a capture or a branch.
    if not env.has_scan_or_gather:
        env.has_scan_or_gather = any(
            info.graph.find_nodes(
                op="call_function", target=torch.ops.aten.gather.default
            )
            for info in graphs
        )
    phis = [
        phi
        for info in graphs
        for phi in info.graph.find_nodes(op="call_function", target=_tracing_ops._phi)
        if isinstance(phi.meta.get("val"), torch.Tensor) and phi.meta["val"].ndim
    ]
    # Ordinary tile subscripts take a mask directly, without inspecting
    # their operands. A tensor index, scan or gather can observe a choice.
    if not phis:
        return
    indexed = any(
        (node.target in (load, store) or node.target in ATOMIC_OPS)
        and any(
            isinstance(arg, torch.fx.Node)
            and isinstance(arg.meta.get("val"), torch.Tensor)
            for arg in node.args[1]
        )
        for info in graphs
        for node in info.graph.nodes
        if node.op == "call_function"
    )
    if not indexed and not env.has_scan_or_gather:
        return
    joins = []
    for phi in phis:
        axes = [
            i
            for i, size in enumerate(phi.meta["val"].shape)
            if (block := env.get_block_id(size)) is not None
            and not env.block_sizes[block].reduction
        ]
        if not axes:
            continue
        left, right = phi.args
        assert isinstance(left, torch.fx.Node) and isinstance(right, torch.fx.Node)
        assert right.target is operator.getitem
        control = right.args[0]
        assert isinstance(control, torch.fx.Node)
        reads = [phi]
        if control.target is _tracing_ops._if:
            # Branch outputs are arranged then before else.
            if cast("int", left.args[1]) > cast("int", right.args[1]):
                left, right = right, left
        else:
            for graph_id in control_flow_child_graph_ids(control):
                body = graphs[graph_id]
                assert isinstance(body, NodeArgsGraphInfo)
                reads.extend(
                    arg
                    for arg, outer in zip(
                        body.graph.find_nodes(op="placeholder"),
                        body.node_args,
                        strict=True,
                    )
                    if outer is left
                )
        lhs, rhs = _merged_source(left), _merged_source(right)
        joins.extend(_TileJoin(control, axis, reads, lhs, rhs) for axis in axes)
    if not joins:
        return
    # Multiple arms (and index/value uses of the same arm) can make the
    # same choice. Share the scalar for identical constant alternatives.
    shared: dict[tuple[torch.fx.Node, int, int], LiveLength] = {}
    _resolve_tile_joins(joins, "value", shared)
    if env.has_scan_or_gather:
        _resolve_scan_joins(joins, shared, indexed=indexed)
    # A pointwise expression needs every input to be a singleton for
    # value broadcasting, but just one live input to restrict an index.
    # A range also keeps its tile mask only when used as an address.
    if indexed:
        _resolve_tile_joins(joins, "index", shared)


def _resolve_tile_joins(
    joins: list[_TileJoin],
    role: Literal["value", "index"],
    shared: dict[tuple[torch.fx.Node, int, int], LiveLength],
) -> None:
    key = "tile_selection" if role == "value" else "index_tile_selection"
    # These provisional names are only keys in the analysis. Allocate a
    # device variable only for a choice with two proven origins.
    slots = {LiveLength(sympy.Dummy(), 1): join for join in joins}
    for slot, join in slots.items():
        for read in join.reads:
            read.meta.setdefault(key, {})[join.axis] = slot

    def choice(source: object, axis: int) -> int | list[LiveLength] | None:
        flags: list[LiveLength] = []
        extent = lane_extent(source, axis, role=role, selections=flags)
        if isinstance(extent, str):
            return 0
        if not isinstance(extent, torch.SymInt):
            return None
        return list(dict.fromkeys(flags)) or 1

    changes = {
        slot: (choice(join.left, join.axis), choice(join.right, join.axis))
        for slot, join in slots.items()
    }
    # A carry can depend on another carry, including through an inner
    # branch. Accumulate the possible origins until none can change.
    origins: dict[LiveLength, set[int | None]] = {slot: set() for slot in slots}
    changed = True
    while changed:
        changed = False
        for slot, arms in changes.items():
            before = len(origins[slot])
            for arm in arms:
                if isinstance(arm, list):
                    for source in arm:
                        # A scan's mask can already be a runtime
                        # condition, independent of these index joins.
                        origins[slot].update(origins.get(source, {0, 1}))
                else:
                    origins[slot].add(arm)
            changed |= len(origins[slot]) != before

    resolved: dict[LiveLength, int | LiveLength | None] = {}
    for slot, found in origins.items():
        if found != {0, 1}:
            resolved[slot] = next(iter(found)) if len(found) == 1 else None
            continue
        left, right = changes[slot]
        if isinstance(left, int) and isinstance(right, int):
            pair = slots[slot].control, left, right
            if pair not in shared:
                shared[pair] = LiveLength.new(1)
            resolved[slot] = shared[pair]
        else:
            resolved[slot] = LiveLength.new(1)

    def assignment(arm: int | list[LiveLength] | None) -> int | TileFlags:
        assert arm is not None
        if isinstance(arm, int):
            return arm
        # One live source (1) suffices to mask an address. One full
        # source (0) suffices to keep a value wide.
        decisive = 1 if role == "index" else 0
        flags = []
        for source in arm:
            origin = resolved.get(source, source)
            if origin == decisive:
                return decisive
            if isinstance(origin, LiveLength):
                flags.append(origin)
        return TileFlags(flags, role == "index") if flags else 1 - decisive

    for slot, join in slots.items():
        result = resolved[slot]
        if isinstance(result, LiveLength):
            join.control.meta.setdefault("length_changes", {})[result] = tuple(
                map(assignment, changes[slot])
            )
        for read in join.reads:
            read.meta[key][join.axis] = result


def _tile_flag(condition: sympy.Basic) -> LiveLength:
    expr = Where(condition, sympy.Integer(1), sympy.Integer(0))
    return LiveLength(cast("sympy.Expr", expr), 1)


def _resolve_scan_joins(
    joins: list[_TileJoin],
    shared: dict[tuple[torch.fx.Node, int, int], LiveLength],
    *,
    indexed: bool,
) -> None:
    """Select the tile masks and hidden storage along with the value.

    A scan resets these properties without changing the visible width.
    As for widths, stop at other joins while walking an arm. This also
    lets a loop use the current flags when computing its next ones.
    """
    slots = []
    for join in joins:
        live = join.reads[0].meta["tile_selection"][join.axis]
        if live is None:
            continue
        short = sympy.Ne(live.expr if isinstance(live, LiveLength) else live, 0)
        tile = _ScanAxis(
            sympy.Dummy(),
            short,
            sympy.Dummy(),
            sympy.Dummy() if indexed else sympy.false,
        )
        slots.append((join, tile))
        for read in join.reads:
            read.meta.setdefault("scan_tile_selection", {})[join.axis] = tile

    def origin(source: object, axis: int) -> _ScanAxis:
        assert isinstance(source, torch.fx.Node)
        scanned = _ScanAxes()
        lane_extent(source, axis, selections=[], reduction_scans=scanned)
        return scanned.tile_masks((source, axis))[source, axis]

    changes = {}
    for join, tile in slots:
        left = origin(join.left, join.axis)
        right = origin(join.right, join.axis)
        changes[tile.mask] = join.control, left.mask, right.mask
        changes[tile.backed] = join.control, left.backed, right.backed
        if indexed:
            changes[tile.live] = join.control, left.live, right.live

    # Fold identical arms, including a carry that keeps its initial flag.
    known = {}
    while True:
        before = len(known)
        for slot, (_, left, right) in changes.items():
            if slot in known:
                continue
            initial = left.xreplace(known)
            if (
                initial in (sympy.true, sympy.false)
                and right.xreplace(known).xreplace({slot: initial}) == initial
            ):
                known[slot] = initial
        if len(known) == before:
            break

    flags = {}
    for slot, (control, left, right) in changes.items():
        if slot in known:
            continue
        a, b = left.xreplace(known), right.xreplace(known)
        if a in (sympy.true, sympy.false) and b in (sympy.true, sympy.false):
            pair = control, int(bool(a)), int(bool(b))
            if pair not in shared:
                shared[pair] = LiveLength.new(1)
            flags[slot] = shared[pair]
        else:
            flags[slot] = LiveLength.new(1)
    known.update({slot: sympy.Ne(flag.expr, 0) for slot, flag in flags.items()})

    def assignment(expr: sympy.Basic) -> int | LiveLength:
        if expr in flags:
            return flags[expr]
        condition = expr.xreplace(known)
        if condition in (sympy.true, sympy.false):
            return int(bool(condition))
        return _tile_flag(condition)

    for slot, flag in flags.items():
        control, left, right = changes[slot]
        control.meta.setdefault("length_changes", {})[flag] = (
            assignment(left),
            assignment(right),
        )
    for join, tile in slots:
        resolved = _ScanAxis(
            known[tile.mask],
            tile.short,
            known[tile.backed],
            known[tile.live] if indexed else sympy.false,
        )
        for read in join.reads:
            read.meta["scan_tile_selection"][join.axis] = resolved


def selected_tile_mask(
    mask: str,
    selections: Sequence[LiveLength],
    fn: DeviceFunction,
    *,
    index: bool = False,
) -> str:
    """Only an index with *all* sources full can bypass a tile mask."""
    if not selections:
        return mask
    live = TileFlags(selections, index).codegen(fn)
    # Triton's interpreter can widen a scalar/vector OR to an integer.
    # Atomic masks need an actual boolean vector.
    return f"((({mask}) | (({live}) == 0)) != 0)"


Padding = tuple[int | LiveLength | None, ...]


class PaddingMemo(dict[tuple[torch.fx.Node, bool], Padding | None]):
    # An index may still require the range-only conflict check even when
    # another operand supplies a known length for its result.
    conflict: bool = False


def _padded_iota_dims(
    node: object,
    *,
    through_loads: bool = False,
    memo: PaddingMemo | None = None,
) -> Padding | None:
    """Logical lengths on padded axes that reach ``node`` lane-wise.

    A static non-power-of-2 ``hl.arange`` is emitted as a power-of-2 range, and
    ``[:, None]`` subscripts, views in its own shape (``LANE_PRESERVING_OPS``)
    and pointwise ops (``rows[:, None] * 9 + cols``) keep its padding lanes in
    place, as does a Philox word drawn at each lane's offset
    (``random_ops._philox_word``); with ``through_loads``, so does a load
    indexed by such a range (``_padded_load_dims``). Triton also tracks
    factory and stack axes, through scans and atomic results. An entry is
    None where no padded axis feeds that dimension.
    """
    from ..language import _tracing_ops
    from ..language import memory_ops
    from ..language import random_ops
    from ..language import view_ops

    if not isinstance(node, torch.fx.Node):
        return None
    if memo is None and through_loads and not _kernel_has_padding(node):
        return None
    if memo is None:
        memo = PaddingMemo()
    if not isinstance(memo, _IndexWalkMemo):
        if "live_axes" in node.meta:
            memo.conflict = True
            return node.meta["live_axes"]
        if (
            node.target is operator.getitem
            and isinstance(parent := node.args[0], torch.fx.Node)
            and "live_axes" in parent.meta
        ):
            # The mean and variance returned by var_mean have the same axes.
            return parent.meta["live_axes"]
    if (captured := _captured_value(node)) is not None:
        value, update = captured
        held = _padded_iota_dims_once(value, through_loads, memo)
        if update is None:
            return held
        # A loop carry keeps its lanes in place (``_phi`` keeps its shape):
        # it is padded as its value before the loop is while the loop's
        # update keeps that padding.  The update reads the carry, so the walk
        # takes the answer for it first and drops what it found from there
        # if the update disagrees.
        key = (node, through_loads)
        before = set(memo)
        memo[key] = held
        updated = _padded_iota_dims_once(update, through_loads, memo)
        if updated != held:
            for stale in set(memo) - before:
                del memo[stale]
            return _padding_differs(memo, held, updated)
        return held
    if node.target is _tracing_ops._phi:
        # The value after a loop or an ``if``, which merges the value before
        # it with the loop's or branch's result.
        found = [_merged_dims(side, through_loads, memo) for side in node.args]
        if found[0] == found[1]:
            return found[0]
        return _padding_differs(memo, *found)
    literal = _literal_padding(node, ranges_only=isinstance(memo, _IndexWalkMemo))
    if literal is not None and node.target is not torch.ops.aten.expand.default:
        if node.target is torch.ops.aten.stack.default:
            tensors = node.args[0]
            assert isinstance(tensors, (list, tuple))
            inherited = _padded_iota_dims_once(tensors[0], through_loads, memo)
            if inherited is not None and len(inherited) + 1 == len(literal):
                axis = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
                assert isinstance(axis, int)
                axis %= len(literal)
                return (*inherited[:axis], literal[axis], *inherited[axis:])
        return literal
    if through_loads and node.target is memory_ops.load:
        return _padded_load_dims(node, memo)
    if (
        not isinstance(memo, _IndexWalkMemo)
        and CompileEnvironment.current().codegen_name == "triton"
    ):
        from ..language.atomic_ops import ATOMIC_OPS

        if node.target is _tracing_ops._mask_to:
            return _padded_iota_dims_once(node.args[0], through_loads, memo)
        if (reduction := _reduction_source(node)) is not None:
            source, reduced = reduction
            lengths = _padded_iota_dims_once(source, through_loads, memo)
            if lengths is None:
                return None
            keep = node.meta["val"].ndim == len(lengths)
            return tuple(
                None if i in reduced else n
                for i, n in enumerate(lengths)
                if keep or i not in reduced
            )
        if through_loads and node.target in ATOMIC_OPS:
            # An atomic returns one previous word per *address*, independent
            # of the shape or validity of the value being added.
            return _padded_load_dims(node, memo)
        if (shaped_by := _fresh_axis_source(node)) is not None:
            return _padded_iota_dims_once(shaped_by, through_loads, memo)
        if node.target is torch.ops.aten.permute.default:
            source = _padded_iota_dims_once(node.args[0], through_loads, memo)
            if source is None:
                return None
            order = node.args[1]
            assert isinstance(order, (tuple, list))
            return tuple(source[i] for i in order if isinstance(i, int))
    if node.target in PADDED_VIEWS:
        base = node.args[0]
        before = base.meta.get("val") if isinstance(base, torch.fx.Node) else None
        after = node.meta.get("val")
        if not isinstance(before, torch.Tensor) or not isinstance(after, torch.Tensor):
            return None
        env = CompileEnvironment.current()
        if (
            node.target in LANE_PRESERVING_OPS
            and before.ndim == after.ndim
            and all(map(env.known_equal, before.shape, after.shape))
        ):
            return _padded_iota_dims_once(base, through_loads, memo)
        if env.codegen_name != "triton" or isinstance(memo, _IndexWalkMemo):
            return None
        positions = view_axis_positions(node.target, before.shape, after.shape)
        if positions is None:
            return None
        lengths = _padded_iota_dims_once(base, through_loads, memo)
        if lengths is None or len(lengths) != len(positions):
            return literal
        axes: list[int | LiveLength | None] = (
            list(literal) if literal else [None] * after.ndim
        )
        for pos, length in zip(positions, lengths, strict=True):
            if (
                pos >= 0
                and length is not None
                and _literal_expand_size(node, pos) is None
            ):
                axes[pos] = length
        return tuple(axes)
    if node.target is view_ops.subscript:
        base = _padded_iota_dims_once(node.args[0], through_loads, memo)
        index = node.args[1]
        if base is None or not isinstance(index, (list, tuple)):
            return None
        consumed = 0
        dims: list[int | LiveLength | None] = []
        for item in index:
            if item is None:
                dims.append(None)
            elif item == slice(None) and consumed < len(base):
                dims.append(base[consumed])
                consumed += 1
            else:
                return None
        return (*dims, *base[consumed:])
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor) or not (
        torch.Tag.pointwise in getattr(node.target, "tags", ())
        or _is_lowered_pointwise(node)
        or node.target is random_ops._philox_word
    ):
        return None
    dims = [None] * val.ndim
    for arg in node.all_input_nodes:
        # Inputs that no iota feeds carry no padding lanes of their own here.
        if (arg_dims := _padded_iota_dims_once(arg, through_loads, memo)) is None:
            continue
        offset = val.ndim - len(arg_dims)
        if offset < 0:
            return None
        for dim, length in enumerate(arg_dims):
            if length is None:
                continue
            previous = dims[offset + dim]
            if previous not in (None, length):
                if isinstance(previous, LiveLength) and isinstance(length, LiveLength):
                    if previous.width != length.width and 1 not in (
                        previous.width,
                        length.width,
                    ):
                        return None
                    size = broadcast_length(previous.expr, length.expr)
                    width = previous.width if length.width == 1 else length.width
                    length = LiveLength(size, width)
                elif isinstance(length, LiveLength):
                    # A padded literal always has more than one lane.
                    continue
                elif not isinstance(previous, LiveLength):
                    return None
            dims[offset + dim] = length
    if CompileEnvironment.current().logical_widths:
        # Unpadded operands have no entry in dims. A full axis beside a
        # varying singleton determines the result size in either order.
        for axis, length in enumerate(reversed(dims), 1):
            if not isinstance(length, LiveLength):
                continue
            for peer in node.all_input_nodes:
                value = peer.meta.get("val")
                if not isinstance(value, torch.Tensor) or value.ndim < axis:
                    continue
                padding = memo.get((peer, through_loads))
                if padding and len(padding) >= axis and padding[-axis] is not None:
                    continue
                size = value.size(-axis)
                if (isinstance(size, int) and size != 1) or (
                    isinstance(size, torch.SymInt) and size._sympy_() == length.width
                ):
                    dims[-axis] = None
                    break
    return tuple(dims)


# How many loads deep ``_padded_iota_dims_once`` follows indices, per thread.
_MAX_LOAD_DEPTH = 32
_walk_depth = threading.local()


def _padded_iota_dims_once(
    node: object,
    through_loads: bool,
    memo: PaddingMemo,
) -> Padding | None:
    """``_padded_iota_dims`` of a node one walk reaches, computed once.

    A value read along several paths (``row + row * 0.5``) is reached once per
    path, so without the walk's ``memo`` a chain of such values is walked
    exponentially many times.  A memo lasts one walk: lowering changes node
    args between walks.
    """
    from ..language import memory_ops

    if not isinstance(node, torch.fx.Node):
        return None
    key = (node, through_loads)
    if key not in memo:
        # Each load the walk follows into its index nests the walk deeper: a
        # long chain of gathers (``cols = a[cols]``) would recurse past
        # Python's limit.  Past ``_MAX_LOAD_DEPTH`` loads the padding is
        # unknown, as where the walk cannot see it, and the access through
        # such an index keeps the lowering it had before loads were followed.
        follows = through_loads and node.target is memory_ops.load
        depth = getattr(_walk_depth, "loads", 0)
        if follows and depth >= _MAX_LOAD_DEPTH:
            return None
        _walk_depth.loads = depth + follows
        try:
            memo[key] = _padded_iota_dims(node, through_loads=through_loads, memo=memo)
        finally:
            _walk_depth.loads = depth
    return memo[key]


def subscript_value_dims(index: Sequence[object]) -> list[tuple[int, ...]]:
    """For each element of ``index``, the subscript of a load or a store, the
    dims of the indexed VALUE that it makes, in order.

    This is the other half of ``utils.indexed_dims``, which gives the dim of
    the TENSOR each element indexes.  An element can take a dim of the one
    and none of the other, so neither is the element's position, and the two
    differ from each other:

    - ``None`` makes one dim of the value (of size 1) and indexes none of the
      tensor;
    - a bare integer and a scalar index (a ``SymInt`` that is no block size:
      ``tile.begin``, a grid index) index a dim of the tensor and make none of
      the value;
    - a tile (a block-size ``SymInt``) and a slice make one;
    - an index tensor makes its own dims (``tensor_indexer_dims``: none for a
      0-d one), and index tensors that broadcast together
      (``should_broadcast_tensor_indexers``) make their broadcast shape at
      the place of the first.

    ``out[i, :, tile]`` gives ``[(), (0,), (1,)]``; ``x[None, rows, 2, :]``
    with a 2-D ``rows`` gives ``[(0,), (1, 2), (), (3,)]``.

    An element is the value of a subscript or the FX node that carries it
    (``node.args[1]`` of a load or store); the count is the same for both,
    and the dims add up to the rank of the value as it is typed.  An index
    that its subscript marks as ``tile.index + offset`` is an index tensor
    here, as it is typed.
    """
    env = CompileEnvironment.current()
    values = [k.meta["val"] if isinstance(k, torch.fx.Node) else k for k in index]
    tensors = [k for k in values if isinstance(k, torch.Tensor)]
    # The broadcast's dims stand where its first tensor indexer does: a
    # position of the subscript, since one tensor may stand in it twice.
    first_tensor = next(
        (n for n, k in enumerate(values) if isinstance(k, torch.Tensor)), None
    )
    broadcast = env.should_broadcast_tensor_indexers(values)
    dims: list[tuple[int, ...]] = []
    rank = 0
    for position, k in enumerate(values):
        if k is None:
            made = 1
        elif isinstance(k, int):
            made = 0
        elif isinstance(k, torch.SymInt):
            made = int(is_block_size_index(k))
        elif isinstance(k, slice):
            made = 1
        elif isinstance(k, torch.Tensor):
            if not broadcast:
                made = len(env.tensor_indexer_dims(k))
            elif position == first_tensor:
                made = len(env.tensor_indexer_broadcast_shape(tensors))
            else:
                made = 0
        else:
            raise exc.InvalidIndexingType(k)
        dims.append(tuple(range(rank, rank + made)))
        rank += made
    return dims


def value_dim_positions(index: Sequence[object]) -> list[int]:
    """For each dim of the value that ``index`` makes, the position of the
    element it runs along: ``x[i, :, tile]`` gives ``[1, 2]``.

    That is the element that makes the dim (``subscript_value_dims``), but
    for the shape that index tensors broadcast to: it is laid out at the
    first one's place, and each of its dims runs along the tensors that size
    it (``tensor_indexer_broadcast_sources``; the first of them stands for
    the dim).  ``x[rows[tile], hl.arange(n)]``, whose two dims are both made
    at position 0, gives ``[0, 1]``.
    """
    env = CompileEnvironment.current()
    values = [k.meta["val"] if isinstance(k, torch.fx.Node) else k for k in index]
    tensors = [
        position for position, k in enumerate(values) if isinstance(k, torch.Tensor)
    ]
    sources = (
        env.tensor_indexer_broadcast_sources(
            [k for k in values if isinstance(k, torch.Tensor)]
        )
        if tensors and env.should_broadcast_tensor_indexers(values)
        else None
    )
    positions: list[int] = []
    for position, dims in enumerate(subscript_value_dims(index)):
        if sources is not None and position == tensors[0] and len(dims) == len(sources):
            positions.extend(
                tensors[sized_by[0][0]] if sized_by else position
                for sized_by in sources
            )
        else:
            positions.extend([position] * len(dims))
    return positions


def index_axes(
    index: Sequence[object],
    fx_node: torch.fx.Node | None = None,
) -> tuple[int, dict[int, list[int | None]]]:
    """The rank of a subscript's result and, for each tensor index by its
    position in the subscript, the result dim each of the index's dims runs
    along (None: none), as ``SubscriptIndexing.compute_shape`` lays them out
    (through the same helpers).

    ``hl.load(x, [i, hl.arange(200)])`` has one dim, along which the range
    runs; ``x[tile, rows, :]`` has three, the second ``rows``'.

    ``fx_node``: the load or store being lowered, whose subscript marks a
    ``tile.index + offset`` entry (``_get_tile_with_offset_info``). Outside a
    broadcast group such an entry is one tile dim, as ``compute_shape`` with
    a state has it, and gets no entry among the tensor indices.
    """
    env = CompileEnvironment.current()
    fake = [
        item.meta.get("val") if isinstance(item, torch.fx.Node) else item
        for item in index
    ]
    group = env.tensor_indexer_broadcast_group(fake)
    tile_positions = {
        position
        for position, k in enumerate(fake)
        if fx_node is not None
        and group is None
        and _get_tile_with_offset_info(k, fx_node, position) is not None
    }
    tensors = [
        (position, k)
        for position, k in enumerate(fake)
        if position not in tile_positions and isinstance(k, torch.Tensor)
    ]
    axes: dict[int, list[int | None]] = {
        position: [None] * k.ndim for position, k in tensors
    }
    rank = 0
    for position, k in enumerate(fake):
        if position in tile_positions:
            rank += 1
        elif isinstance(k, torch.Tensor):
            if group is None:
                for dim in env.tensor_indexer_dim_sources(k):
                    if dim is not None:
                        axes[position][dim] = rank
                    rank += 1
            elif position == group[0]:
                for sources in env.tensor_indexer_broadcast_sources(group[1]):
                    for i, dim in sources:
                        axes[tensors[i][0]][dim] = rank
                    rank += 1
        elif k is None or isinstance(k, slice) or is_block_size_index(k):
            rank += 1
    return rank, axes


def load_index_axes(node: torch.fx.Node) -> dict[int, list[int | None]] | None:
    """``index_axes`` of the load ``node``'s subscript; None when they do not
    add up to the load's rank."""
    index = node.args[1]
    val = node.meta.get("val")
    if not isinstance(index, (list, tuple)) or not isinstance(val, torch.Tensor):
        return None
    rank, axes = index_axes(index)
    return axes if rank == val.ndim else None


def _padded_load_dims(
    node: torch.fx.Node,
    memo: PaddingMemo,
) -> Padding | None:
    """``_padded_iota_dims`` of a load: the padded iotas its tensor indices
    carry into the dims ``load_index_axes`` gives them.

    ``hl.load(x, [i, hl.arange(200)])`` has one dim, of the range's padded
    size 256, whose first 200 lanes it loads.
    """
    index = node.args[1]
    if (axes := load_index_axes(node)) is None:
        return None
    assert isinstance(index, (list, tuple))

    def lanes(position: int) -> Padding | None:
        return _padded_iota_dims_once(index[position], True, memo)

    return padded_index_dims(node.meta["val"].shape, index, axes, lanes)


def padded_index_dims(
    shape: ShapeLike,
    index: Sequence[object],
    axes: dict[int, list[int | None]],
    lanes: Callable[[int], Padding | None],
) -> Padding | None:
    """Logical lengths of the axes made by a group of index tensors.

    Only axes that actually coincide in ``index_axes`` broadcast. A selected
    singleton takes the length of its peer, which may itself be selected.
    A literal range still masks its own padding beside an unpadded index.
    """
    found: list[dict[int | LiveLength | None, tuple[int, int]]] = [{} for _ in shape]
    for position, dims in axes.items():
        if (lengths := lanes(position)) is None or len(lengths) != len(dims):
            lengths = (None,) * len(dims)
        for dim, (axis, length) in enumerate(zip(dims, lengths, strict=True)):
            if axis is not None:
                found[axis][length] = position, dim
    result: list[int | LiveLength | None] = []
    for axis, sources in enumerate(found):
        if len(sources) <= 1:
            result.append(next(iter(sources), None))
            continue
        fixed = [n for n in sources if isinstance(n, int)]
        if len(fixed) > 1:
            return None
        size = shape[axis]
        live = [n for n in sources if isinstance(n, LiveLength)]
        if fixed or None in sources:
            # Even a power-of-two peer can need padding when a selected
            # index has a wider backing. Keep that peer's fixed bound.
            length = fixed[0] if fixed else None
            if live:
                pos, dim = sources[length]
                entry = index[pos]
                if isinstance(entry, torch.fx.Node):
                    entry = entry.meta["val"]
                assert isinstance(entry, torch.Tensor)
                peer = entry.size(dim)
                # The result backing can depend on the configuration.
                # Retain the fixed bound for shape reads even before we
                # know whether this particular config needs a gather.
                if isinstance(peer, int) and (
                    not isinstance(size, int) or next_power_of_2(peer) < size
                ):
                    width = size if isinstance(size, int) else _to_sympy(size)
                    result.append(LiveLength(sympy.Integer(length or peer), width))
                    continue
            result.append(length)
            continue
        # Right-fold so a chain of choices includes each suffix once.
        expr = live[-1].expr
        for other in reversed(live[:-1]):
            expr = broadcast_length(other.expr, expr)
        result.append(
            LiveLength(expr, size if isinstance(size, int) else _to_sympy(size))
        )
    return tuple(result)


def _kernel_nodes(node: torch.fx.Node) -> Iterator[torch.fx.Node]:
    """The nodes of every graph of the kernel ``node`` belongs to."""
    from .device_ir import tls

    lowering = getattr(tls, "device_irs", None)
    device_ir = lowering[-1] if lowering else HostFunction.current().device_ir
    for graph in (node.graph, *(info.graph for info in device_ir.graphs)):
        yield from graph.nodes


def _kernel_has_padding(node: torch.fx.Node) -> bool:
    """Skip walking potentially deep load chains in kernels without padding."""
    from ..language.creation_ops import full

    sources: set[object] = {torch.ops.prims.iota.default}
    if CompileEnvironment.current().codegen_name == "triton":
        sources.update(
            (
                full,
                torch.ops.aten.full.default,
                torch.ops.aten.stack.default,
                torch.ops.aten.expand.default,
            )
        )
    return any(
        "tracing_input" in other.meta
        or "live_axes" in other.meta
        or other.target in sources
        and _has_padding(_literal_padding(other))
        for other in _kernel_nodes(node)
    )


def _is_a_blocks_dim(size: object) -> bool:
    """Whether a dim of extent ``size`` is typed as a block's, as a tile's
    and a slice's are: ``size`` is the size of the block it resolves to
    (``resolve_block_id``), and such a dim has the block's extent and mask.
    A loop index of ``hl.grid`` resolves to its loop's block too and is no
    block's size (``hl.zeros([i])``)."""
    if not isinstance(size, torch.SymInt):
        return False
    env = CompileEnvironment.current()
    block_id = env.resolve_block_id(size)
    return block_id is not None and env.known_equal(size, env.block_sizes[block_id].var)


def _has_a_dim_that_may_be_padded(node: torch.fx.Node) -> bool:
    """Whether ``node`` is a value of the kernel's device code with a dim
    that may be held in more lanes than it has elements, with no mask that
    tells them apart.

    A static extent that is not a power of two is held in the next power of
    two lanes (``hl.arange(3)`` and ``hl.zeros([3])`` are four), and where a
    lowering reads such a value its dim is typed with the lane count: three
    elements in four lanes and four elements have the same shape.  A length
    computed from a block size is padded as well and is no block
    (``hl.arange(3 * tile.block_size)`` is 24 elements in 32 lanes at a
    block size of eight).  So every dim counts that is not typed as a
    block's (``_is_a_blocks_dim``) and has more than one element.  A host
    tensor has its elements and no lanes.
    """
    from ..language import _tracing_ops

    if node.target is _tracing_ops._host_tensor:
        return False
    # A node of several values (a sort, a top-k) is read through a node of
    # each: the walk meets those.
    val = node.meta.get("val")
    return isinstance(val, torch.Tensor) and any(
        not _is_a_blocks_dim(size) and not (isinstance(size, int) and size == 1)
        for size in val.shape
    )


def _padded_lanes_among_inputs(node: torch.fx.Node) -> bool:
    """Whether a value with a dim that may be padded
    (``_has_a_dim_that_may_be_padded``) is among the values ``node`` is
    computed from, ``node`` included, or one of those values cannot be
    followed.

    ``_padded_iota_dims`` tells where it finds a padded literal range and
    takes every op it does not follow for one that has none, so its finding
    none says nothing. Here
    every argument of every node is followed (a load's index, an atomic's),
    and a placeholder to the outer value it captures and, for a loop carry,
    to the carry's update.  The result of a loop or an ``if``, whose body is
    another graph, and a placeholder that captures nothing (a combine
    function's parameter) are not followed and count as computed from such a
    value where the kernel holds one: a known limit, as such a result need
    not be.
    """
    from ..language import _tracing_ops

    if not any(map(_has_a_dim_that_may_be_padded, _kernel_nodes(node))):
        return False
    seen: set[torch.fx.Node] = set()
    pending = [node]
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        if value.op == "placeholder":
            if (captured := _captured_value(value)) is None:
                return True
            pending.extend(v for v in captured if isinstance(v, torch.fx.Node))
            continue
        if (
            value.target is _tracing_ops._phi
            or value.target is _tracing_ops._while_loop
            or value.target is _tracing_ops._if
            or _tracing_ops.is_for_loop_target(value.target)
            or _has_a_dim_that_may_be_padded(value)
        ):
            return True
        pending.extend(value.all_input_nodes)
    return False


def may_hold_padding_lanes(value: torch.fx.Node, dim: int) -> bool:
    """Whether ``value`` may hold lanes that are no elements, or values
    computed from such lanes, for an op along its dim ``dim`` whose result is
    read by code that no longer finds what ``value`` was computed from.

    ``dim`` has to be typed as a block's (``_is_a_blocks_dim``), whatever
    the value is computed from: ``torch.ones_like`` of a load through a
    range reads none of the range's data and has its lanes.  And no value
    with a dim that may be padded may be among those ``value`` is computed
    from (``_padded_lanes_among_inputs``): another dim of ``value`` itself,
    or a value reduced before it reaches ``value``, which is right only
    where that reduction masks the lanes.
    """
    if not _is_a_blocks_dim(value.meta["val"].shape[dim]):
        return True
    return _padded_lanes_among_inputs(value)


def _is_lowered_pointwise(node: torch.fx.Node) -> bool:
    """Whether ``node`` holds an elementwise buffer of a lowering that made
    several (``_inductor_lowering_extra``), such as var_mean's squared
    deviations: lane-wise like the pointwise ops above.  Only var_mean's
    lowering makes such buffers (``var_mean_helper_``), each element read at
    its own index; one that reindexed its inputs (a permute, a flip) would
    not keep the padding lanes in place and would need a narrower test."""
    from ..language import _tracing_ops
    from .inductor_lowering import PointwiseLowering

    return node.target is _tracing_ops._inductor_lowering_extra and isinstance(
        node.meta.get("lowering"), PointwiseLowering
    )


def _operand_dims_in_code(node: torch.fx.Node, arg: torch.fx.Node) -> list[int] | None:
    """The dims of ``node``'s value that the dims of its tensor operand
    ``arg``, which has fewer, lie on in the generated code; None where they
    are the last dims, as PyTorch aligns them.

    An Inductor lowering subscripts such an operand
    (``InductorLowering.input_asts``, whose test and call these are): a dim
    goes to a dim of the value with its block or its size
    (``TileStrategyDispatch.broadcast_expand_dims``), which need not be the
    one at its place from the end.  Other lowerings pass the operand as it
    is, and Triton aligns it at the last dims.
    """
    from .inductor_lowering import InductorLowering
    from .inductor_lowering import to_symint

    lowering = node.meta.get("lowering")
    val = node.meta.get("val")
    arg_val = arg.meta.get("val")
    if (
        not isinstance(lowering, InductorLowering)
        or not isinstance(val, torch.Tensor)
        or not isinstance(arg_val, torch.Tensor)
    ):
        return None
    output_shape = tuple(map(to_symint, lowering.buffer.get_size()))
    if not (
        0 < arg_val.ndim < len(output_shape)
        and CompileEnvironment.current().backend.expands_broadcast_dims()
    ):
        return None
    expansion = DeviceFunction.current().tile_strategy.broadcast_expand_dims(
        tuple(arg_val.shape), output_shape
    )
    placed = [dim for dim, entry in enumerate(expansion) if entry == ":"]
    # The expansion has a dim for each dim of the code: where a flattened
    # loop's blocks are one of them it does not say which dims of the type
    # the operand's lie on.
    if len(expansion) != val.ndim or len(placed) != arg_val.ndim:
        return None
    return placed


class _Lanes(enum.Enum):
    """``_lanes_in_code``'s answer for a value whose lanes it cannot place."""

    UNKNOWN = enum.auto()


def _dims_in_code(node: object) -> tuple[bool, ...] | None:
    """For the index ``node`` of an access, where the access may add masks
    of its own: None for every dim; else, for each dim, whether the
    generated code is known to have the dim's lanes.

    A mask goes along the axis that the lanes of a dim lie on, and they lie
    where the code puts them (``_lanes_in_code``).  An index whose code has
    the lanes of its type takes the masks at each dim.  A dim that the code
    is known not to have, and every dim of an index whose lanes are not
    known, is left as it was: no mask of its own block, and its padding
    term by the dim's size (``_size_names_a_masked_reduction_dim``)."""
    lanes = _lanes_in_code(node, {})
    if lanes is not _Lanes.UNKNOWN:
        return lanes
    val = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    return (False,) * (val.ndim if isinstance(val, torch.Tensor) else 0)


def _lanes_in_code(
    node: object, memo: dict[torch.fx.Node, tuple[bool, ...] | _Lanes | None]
) -> tuple[bool, ...] | _Lanes | None:
    """Where the lanes of the tensor that ``node`` holds lie in the
    generated code.

    None: as its type says, each dim of more than one element a dim of
    lanes; nothing behind the value lays lanes out otherwise.  A tuple: for
    each dim of the type, whether the code has the dim's lanes; a dim
    without them is one lane.  ``_Lanes.UNKNOWN``: something behind the
    value lays lanes out otherwise, and a node between does not say where
    they went.

    One thing lays lanes out otherwise than the type: a pointwise operand
    of fewer dims lies where the lowering puts it
    (``_operand_dims_in_code``). Some rewrites elide singleton axes and
    placement then follows the block. The lanes pass
    through a subscript of ``None`` and full slices, a pointwise op,
    ``permute``, ``unsqueeze``, a value that a loop or branch body captures
    and one that a loop or branch gives.  Any other node has the lanes of
    its type where each of its inputs has, and unknown ones otherwise; so
    has a captured value that cannot be followed.
    """
    if not isinstance(node, torch.fx.Node):
        return None
    # The nodes behind one another are answered from a stack, not by
    # recursion: an index can stand behind a chain of hundreds of gathers.
    stack = [node]
    opened: set[torch.fx.Node] = set()
    while stack:
        current = stack[-1]
        if current not in memo:
            behind = [arg for arg in _lanes_read_by(current) if arg not in memo]
            if behind and current not in opened:
                opened.add(current)
                stack.extend(behind)
                continue
            # Until its answer is in: a node that reads itself other than as
            # a loop's carry.
            memo[current] = _Lanes.UNKNOWN
            memo[current] = _lanes_in_code_of(current, memo)
        stack.pop()
    return memo[node]


def _lanes_read_by(node: torch.fx.Node) -> list[torch.fx.Node]:
    """The nodes whose answers ``_lanes_in_code_of`` asks for first (a loop
    carry's update is asked once the carry has its own)."""
    from ..language import _tracing_ops

    if (captured := _captured_value(node)) is not None:
        return [captured[0]]
    if node.op == "placeholder" or _is_control(node):
        return []
    if node.target is _tracing_ops._phi:
        sources = [_merged_source(side) for side in node.args]
    elif node.target is operator.getitem and _is_control(node.args[0]):
        sources = [_merged_source(node)]
    else:
        return node.all_input_nodes
    return [source for source in sources if isinstance(source, torch.fx.Node)]


def _lanes_in_code_of(
    node: torch.fx.Node,
    memo: dict[torch.fx.Node, tuple[bool, ...] | _Lanes | None],
) -> tuple[bool, ...] | _Lanes | None:
    """``_lanes_in_code`` of a node that the walk has no answer for yet."""
    from ..language import _tracing_ops
    from ..language import view_ops

    env = CompileEnvironment.current()

    def as_typed(value: torch.Tensor) -> tuple[bool, ...]:
        return tuple(env.size_hint(size) != 1 for size in value.shape)

    def settled(dims: Sequence[bool], value: torch.Tensor) -> tuple[bool, ...] | None:
        return None if tuple(dims) == as_typed(value) else tuple(dims)

    def as_its_inputs() -> _Lanes | None:
        typed = all(_lanes_in_code(arg, memo) is None for arg in node.all_input_nodes)
        return None if typed else _Lanes.UNKNOWN

    if (captured := _captured_value(node)) is not None:
        value, update = captured
        held = _lanes_in_code(value, memo)
        if update is not None:
            # A loop carry is laid out as its value before the loop where the
            # loop's update keeps that layout.  The update reads the carry,
            # so the walk takes the answer for it first and drops what it
            # found from there if the update disagrees.
            before = set(memo)
            memo[node] = held
            if _lanes_in_code(update, memo) != held:
                for stale in set(memo) - before:
                    del memo[stale]
                return _Lanes.UNKNOWN
        return held
    if node.op == "placeholder":
        return _Lanes.UNKNOWN
    if node.target is _tracing_ops._phi:
        before_it, after_it = (_merged_lanes(side, memo) for side in node.args)
        return before_it if before_it == after_it else _Lanes.UNKNOWN
    if node.target is operator.getitem and _is_control(node.args[0]):
        return _merged_lanes(node, memo)
    if _is_control(node):
        return _Lanes.UNKNOWN
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor):
        return as_its_inputs()
    if node.target is view_ops.subscript:
        base_node, index = node.args[0], node.args[1]
        base_val = (
            base_node.meta.get("val") if isinstance(base_node, torch.fx.Node) else None
        )
        if (
            not isinstance(base_val, torch.Tensor)
            or not isinstance(index, (list, tuple))
            or not all(item is None or item == slice(None) for item in index)
            or sum(item is not None for item in index) > base_val.ndim
        ):
            return as_its_inputs()
        base = _lanes_in_code(base_node, memo)
        if base is _Lanes.UNKNOWN:
            return _Lanes.UNKNOWN
        kept = iter(as_typed(base_val) if base is None else base)
        dims = [False if item is None else next(kept) for item in index]
        return settled([*dims, *kept], val)
    if node.target is torch.ops.aten.permute.default:
        base = _lanes_in_code(node.args[0], memo)
        order = node.args[1] if isinstance(node.args[1], (list, tuple)) else []
        dims = [dim for dim in order if isinstance(dim, int)]
        if not isinstance(base, tuple) or len(dims) != len(base):
            return base if base is None else _Lanes.UNKNOWN
        return settled([base[dim] for dim in dims], val)
    if node.target is torch.ops.aten.unsqueeze.default:
        base = _lanes_in_code(node.args[0], memo)
        dim = node.args[1]
        if not isinstance(base, tuple) or not isinstance(dim, int):
            return base if base is None else _Lanes.UNKNOWN
        dim = dim + val.ndim if dim < 0 else dim
        return settled([*base[:dim], False, *base[dim:]], val)
    if not (
        torch.Tag.pointwise in getattr(node.target, "tags", ())
        or _is_lowered_pointwise(node)
    ):
        return as_its_inputs()
    dims = [False] * val.ndim
    for arg in node.all_input_nodes:
        lanes = _lanes_in_code(arg, memo)
        arg_val = arg.meta.get("val")
        if lanes is _Lanes.UNKNOWN:
            return _Lanes.UNKNOWN
        if not isinstance(arg_val, torch.Tensor) or arg_val.ndim == 0:
            continue
        offset = val.ndim - arg_val.ndim
        if offset < 0:
            return _Lanes.UNKNOWN
        placed = (_operand_dims_in_code(node, arg) if offset else None) or range(
            offset, val.ndim
        )
        arg_dims = as_typed(arg_val) if lanes is None else lanes
        for dim, has_lanes in zip(placed, arg_dims, strict=True):
            dims[dim] = dims[dim] or has_lanes
    return settled(dims, val)


def _is_control(node: object) -> bool:
    """Whether ``node`` is a loop or a branch: its results are the outputs of
    other graphs."""
    from ..language import _tracing_ops

    return isinstance(node, torch.fx.Node) and (
        _tracing_ops.is_for_loop_target(node.target)
        or node.target is _tracing_ops._while_loop
        or node.target is _tracing_ops._if
    )


def _merged_lanes(
    side: object, memo: dict[torch.fx.Node, tuple[bool, ...] | _Lanes | None]
) -> tuple[bool, ...] | _Lanes | None:
    """``_lanes_in_code`` of a value that a loop or branch gives; unknown
    where the graph that holds it is not found (``_merged_source``)."""
    source = _merged_source(side)
    return source if isinstance(source, _Lanes) else _lanes_in_code(source, memo)


def _merged_source(side: object) -> object:
    """What holds the value that a loop or branch gives as ``side``: the
    body's or the branch's output that a result names, or the outer value
    that a branch passes through (``_merged_dims`` finds them the same way);
    ``_Lanes.UNKNOWN`` where the graph that holds the output is not found."""
    from ..language import _tracing_ops

    if not isinstance(side, torch.fx.Node) or side.target is not operator.getitem:
        return side
    control, index = side.args
    assert isinstance(control, torch.fx.Node)
    if _tracing_ops.is_for_loop_target(control.target):
        graph_id = control.args[0]
    elif control.target is _tracing_ops._while_loop:
        graph_id = control.args[1]
    elif control.target is _tracing_ops._if:
        assert isinstance(index, int)
        if (infos := _graph_infos(control)) is None:
            return _Lanes.UNKNOWN
        source = _if_result_source(control, index, infos)
        if not isinstance(source, tuple):
            return source
        graph_id, index = source
    else:
        return side
    assert isinstance(index, int)
    if (outputs := _graph_outputs(control, graph_id)) is None:
        return _Lanes.UNKNOWN
    return outputs[index]


def _captured_value(node: torch.fx.Node) -> tuple[torch.fx.Node, object] | None:
    """``(value, update)``: the value a loop or branch body reads through
    ``node``, the outer node behind a placeholder that captures one (``cols``,
    loaded before a loop, is ``cols_copy_0`` inside it) or the value a
    ``_new_var`` copy reads, and for a value the loop carries the body's
    output that holds its next value (else None).  None for other nodes, for
    a combine function's parameters (``HelperFunctionGraphInfo``), which
    capture nothing, and for a ``while`` condition's read of a carry, whose
    update is in the body."""
    from ..language import _tracing_ops
    from .device_ir import HelperFunctionGraphInfo
    from .device_ir import NodeArgsGraphInfo

    if node.target is _tracing_ops._new_var:
        value = node.args[0]
        return (value, None) if isinstance(value, torch.fx.Node) else None
    if node.op != "placeholder":
        return None
    if (outer := node.meta.get("tracing_input")) is not None:
        return outer, None
    if (infos := _graph_infos(node)) is None:
        return None
    for info in infos:
        if (
            info.graph is not node.graph
            or not isinstance(info, NodeArgsGraphInfo)
            or isinstance(info, HelperFunctionGraphInfo)
        ):
            continue
        outer = info.placeholder_to_outer_arg(node)
        # A loop carries ``outer`` when a ``_phi`` after it merges ``outer``
        # with one of its results, ``getitem(loop, index)``.
        for phi in outer.users:
            if phi.target is not _tracing_ops._phi or phi.args[0] is not outer:
                continue
            result = phi.args[1]
            if (
                not isinstance(result, torch.fx.Node)
                or result.target is not operator.getitem
            ):
                continue
            loop, index = result.args
            assert isinstance(loop, torch.fx.Node)
            if loop.target is _tracing_ops._while_loop:
                if loop.args[0] == info.graph_id:
                    return None
                body = loop.args[1]
            elif _tracing_ops.is_for_loop_target(loop.target):
                body = loop.args[0]
            else:
                continue
            if body == info.graph_id:
                (output,) = node.graph.find_nodes(op="output")
                outputs = output.args[0]
                assert isinstance(outputs, (list, tuple)) and isinstance(index, int)
                return outer, outputs[index]
        return outer, None
    return None


class _IndexWalkMemo(PaddingMemo):
    """Check the original range-only restriction on conflicting merges.
    A newly visible factory or scan may share its padding with the other
    arm, or take the branch's predicate (``padding_lengths``)."""


def _padding_differs(
    memo: PaddingMemo,
    *found: Padding | None,
) -> None:
    """The padding of merged values ``found`` that disagree: unknown (None),
    and a refusal for an index walk (``_IndexWalkMemo``) when one of them
    has a padded iota, whose lanes an unmasked access would then read or
    write in some iterations or branches."""
    memo.conflict = True
    if isinstance(memo, _IndexWalkMemo) and any(map(_has_padding, found)):
        raise exc.BackendUnsupported(
            CompileEnvironment.current().backend.name,
            "an index over a padded hl.arange whose padding a loop or branch changes",
        )
    return None


def _merged_dims(
    side: object,
    through_loads: bool,
    memo: PaddingMemo,
) -> Padding | None:
    """``_padded_iota_dims`` of a value a ``_phi`` merges: of the loop body's
    output a loop's result names, and of the branch output or the outer value
    a branch passes through that an ``if`` result names
    (``_if_result_source``).  None, unknown, where the graph holding the
    output is not found."""
    from ..language import _tracing_ops

    if not isinstance(side, torch.fx.Node) or side.target is not operator.getitem:
        return _padded_iota_dims_once(side, through_loads, memo)
    control, index = side.args
    assert isinstance(control, torch.fx.Node)
    if _tracing_ops.is_for_loop_target(control.target):
        graph_id = control.args[0]
    elif control.target is _tracing_ops._while_loop:
        graph_id = control.args[1]
    elif control.target is _tracing_ops._if:
        assert isinstance(index, int)
        if (infos := _graph_infos(control)) is None:
            return None
        source = _if_result_source(control, index, infos)
        if not isinstance(source, tuple):
            # The outer value the branch passes through (None: not a node).
            return _padded_iota_dims_once(source, through_loads, memo)
        graph_id, index = source
    else:
        return _padded_iota_dims_once(side, through_loads, memo)
    assert isinstance(index, int)
    if (outputs := _graph_outputs(control, graph_id)) is None:
        return None
    return _padded_iota_dims_once(outputs[index], through_loads, memo)


def _has_padding(dims: Padding | None) -> bool:
    """Whether a padded iota feeds one of ``dims`` (``_padded_iota_dims``)."""
    return dims is not None and any(length is not None for length in dims)


def _device_ir_graphs() -> list[Sequence[GraphInfo]]:
    """The graphs of the device IR being lowered, or the graphs codegen reads:
    its per-config copies, whose ``placeholder_to_outer_arg`` returns the
    original graphs' nodes, and those originals."""
    from .device_ir import tls

    if lowering := getattr(tls, "device_irs", None):
        return [lowering[-1].graphs]
    result: list[Sequence[GraphInfo]] = []
    if DeviceFunction.has_current():
        result.append(DeviceFunction.current().codegen.codegen_graphs)
    if HostFunction.has_current():
        result.append(HostFunction.current().device_ir.graphs)
    return result


def _if_result_source(
    if_node: torch.fx.Node, index: int, infos: Sequence[GraphInfo]
) -> tuple[int, int] | object:
    """Where result ``index`` of the ``_if`` ``if_node`` comes from: a branch
    output, as ``(graph_id, output_index)``, or the outer value the branch
    that does not write the variable passes through.
    ``WalkDeviceAST._create_if_subgraph`` lays the results out as the if
    branch's slot of each of ``branches_outputs``, then the else branch's."""
    from .device_ir import IfGraphInfo

    if_graph_id = if_node.args[1]
    assert isinstance(if_graph_id, int)
    info = infos[if_graph_id]
    assert isinstance(info, IfGraphInfo) and info.branches_outputs is not None
    side, entry = divmod(index, len(info.branches_outputs))
    slot = info.branches_outputs[entry][side]
    if isinstance(slot, int):
        graph_id = if_node.args[1 + side]
        assert isinstance(graph_id, int)
        return graph_id, slot
    # The other branch writes the variable, so it takes it as an input.
    names = (info.else_arg_names, info.if_arg_names)[side]
    args = if_node.args[4 - side]
    assert names is not None and isinstance(args, (list, tuple))
    return args[names.index(slot)]


def _graph_infos(node: torch.fx.Node) -> Sequence[GraphInfo] | None:
    """The graphs, by graph id, of the device IR ``node``'s graph is in
    (``_device_ir_graphs``), or None when none holds it."""
    for infos in _device_ir_graphs():
        if any(info.graph is node.graph for info in infos):
            return infos
        # A shape read during tracing can refer to a completed branch
        # before the enclosing graph itself has been registered.
        mode = proxy_tensor.get_proxy_mode()
        if mode is not None and mode.tracer.graph is node.graph:
            return infos
    return None


def _graph_outputs(node: torch.fx.Node, graph_id: object) -> list[object] | None:
    """The outputs of graph ``graph_id`` of the device IR ``node``'s graph is
    in (``_graph_infos``), or None when no device IR holds that graph."""
    if (infos := _graph_infos(node)) is None:
        return None
    (output,) = next(
        info for info in infos if info.graph_id == graph_id
    ).graph.find_nodes(op="output")
    outputs = output.args[0]
    assert isinstance(outputs, (list, tuple))
    return list(outputs)


def _index_node(state: CodegenState, index_position: int) -> object:
    """The index at ``index_position`` of the access being generated, or
    None where the access has no such index."""
    try:
        return state.fx_node.args[1][index_position]  # type: ignore[union-attr, index]
    except (AttributeError, IndexError, TypeError):
        return None


def padding_lengths(
    node: torch.fx.Node,
    *,
    index: bool = False,
) -> Padding | None:
    """Logical lengths shared by shape reads, statistics and memory accesses."""
    if not _kernel_has_padding(node):
        return None
    memo = PaddingMemo()
    dims = _padded_iota_dims(node, through_loads=True, memo=memo)
    if index and memo.conflict:
        # Keep the existing refusal for range indices whose padding changes.
        # The range-only walk deliberately ignores factory and scan metadata.
        _padded_iota_dims(node, through_loads=True, memo=_IndexWalkMemo())
    return dims


def _scan_axis(node: torch.fx.Node, axis: int) -> _ScanAxis | None:
    scanned = _ScanAxes()
    if isinstance(lane_extent(node, axis, selections=[], reduction_scans=scanned), str):
        return scanned.tile_masks((node, axis))[node, axis]
    return None


def reduction_uses_tile(
    node: torch.fx.Node, axis: int, length: int | LiveLength | None
) -> bool | sympy.Basic:
    """Whether a reduction also clips this axis to the current tile.

    A derived factory width can simplify to the tile's block symbol. As in
    ref_mode.record_tile_shape, the block owns it only when the selected
    size actually equals that width. A scan or gather axis is independent.
    """
    # A loop or branch can see the result only through a placeholder. Gate
    # the walk once per kernel, then follow the actual operand across graphs.
    env = CompileEnvironment.current()
    if (
        env.has_scan_or_gather or (env.logical_widths and env.has_padded_factories)
    ) and (scan := _scan_axis(node, axis)) is not None:
        mask = scan.reduction_mask()
    else:
        mask = _factory_uses_tile(length, node, axis)
    if mask is sympy.true:
        return True
    return False if mask is sympy.false else mask


def _factory_uses_tile(
    length: int | LiveLength | None, node: torch.fx.Node, axis: int
) -> sympy.Basic:
    if isinstance(length, LiveLength):
        width = length.width
        if not isinstance(width, sympy.Symbol):
            env = CompileEnvironment.current()
            if (
                not isinstance(width, sympy.Add)
                or (block := env.widened_block_ids.get(width)) is None
            ):
                return sympy.true
            width = env.block_sizes[block].symbol()
        # Cancel BLOCK before rendering the condition. A constexpr on
        # the left of a tensor sum can wrap the tensor in the interpreter.
        return sympy.Eq(sympy.Add(length.expr, sympy.Mul(-1, width)), 0)
    # A fixed BLOCK + c can share the backing of a varying size.
    # It has no tile mask of its own.
    if (
        (widened := CompileEnvironment.current().widened_block_ids)
        and isinstance(size := node.meta["val"].size(axis), torch.SymInt)
        and isinstance(expr := size._sympy_(), sympy.Add)
        and widened.get(expr) is not None
    ):
        return sympy.false
    return sympy.true


class _IndexLengths(NamedTuple):
    masks: Padding
    singletons: Padding
    peer_mask: set[int]
    widths: dict[int, int]


def broadcast_width(src: SymIntLike, dest: SymIntLike, config: Config) -> int | None:
    """New physical lane count when an operand needs a different backing."""
    a = _resolve_configured_extent(src, config)
    b = _resolve_configured_extent(dest, config)
    if a is None or b is None:
        return None
    source = next_power_of_2(max(1, a))
    target = next_power_of_2(max(1, b))
    return target if source != target and source > 1 else None


def selected_index_axes(
    index: Sequence[object], positions: dict[int, list[int | None]]
) -> Iterator[int]:
    """Result axes on which a tensor index can have a selected length."""
    for pos, dims in positions.items():
        entry = index[pos]
        assert isinstance(entry, torch.fx.Node)
        if (domain := padding_lengths(entry)) and len(domain) == len(dims):
            for dest, length in zip(dims, domain, strict=True):
                if dest is not None and isinstance(length, LiveLength):
                    yield dest


def codegen_padding(
    node: torch.fx.Node,
    fn: DeviceFunction,
    *,
    index: bool = False,
    physical_dims: Sequence[Sequence[int]] | None = None,
    broadcast: _IndexLengths | None = None,
) -> tuple[int | str | None, ...] | None:
    """Replace runtime lengths by the mask over their backing lanes."""
    dims = broadcast.masks if broadcast else padding_lengths(node, index=index)
    if dims is None:
        return None

    def mask(length: LiveLength, axis: int) -> str:
        rank = len(dims)
        if physical_dims is not None:
            axis += sum(map(len, physical_dims)) - rank
            axis = next(i for i, group in enumerate(physical_dims) if axis in group)
            rank = len(physical_dims)
        width = length.width
        if not isinstance(width, int):
            from .inductor_lowering import to_symint

            # The arithmetic node for this size is a device scalar.
            # arange needs the same constexpr as the allocation.
            (width,) = fn.tile_strategy.shape_dims([to_symint(width)])
        size = fn.sympy_expr(length.expr)
        if broadcast and axis in broadcast.peer_mask:
            # Only the other index restricts a broadcast singleton. Use
            # the rounded physical width, including for configured sums.
            size = f"tl.where({length.singleton_test(fn)}, {width}, {size})"
        return _lane_mask(width, size, axis, rank)

    return tuple(
        mask(length, i) if isinstance(length, LiveLength) else length
        for i, length in enumerate(dims)
    )


def _broadcast_index_lengths(
    state: CodegenState, index: Sequence[object], output_size: ShapeLike
) -> dict[int, _IndexLengths]:
    """Per index, the lengths to mask and the axes that may need lane zero.

    Keep each index's own bounds on a non-singleton path, even for a
    mismatched pair. When one length is one, the peer supplies the mask.
    If all lengths are one, their broadcast still has just one lane.
    """
    _, axes = index_axes(index)
    inputs = {
        pos: padding_lengths(node, index=True) or (None,) * len(dims)
        for pos, dims in axes.items()
        if dims and isinstance(node := _index_node(state, pos), torch.fx.Node)
    }
    shared = padded_index_dims(output_size, index, axes, inputs.get)
    if shared is None:
        return {}
    env = CompileEnvironment.current()
    result = {}
    masked: set[int] = set()
    for pos, lengths in inputs.items():
        if len(lengths) != len(axes[pos]):
            continue
        masks = list(lengths)
        singletons: list[LiveLength | None] = [None] * len(lengths)
        peer_mask: set[int] = set()
        widths: dict[int, int] = {}
        for dim, axis in enumerate(axes[pos]):
            length = lengths[dim]
            if axis is None:
                continue
            target = shared[axis]
            entry = index[pos]
            assert isinstance(entry, torch.Tensor)
            if not isinstance(length, LiveLength):
                if isinstance(target, LiveLength) and target.expr.is_Integer:
                    dst = broadcast_width(
                        entry.size(dim), output_size[axis], state.config
                    )
                    if dst is not None:
                        widths[dim] = dst
                        masks[dim] = LiveLength(target.expr, dst)
                continue
            dst = broadcast_width(entry.size(dim), output_size[axis], state.config)
            if dst is not None:
                widths[dim] = dst
                masks[dim] = LiveLength(length.expr, dst)
            if (
                isinstance(target, LiveLength)
                and not target.expr.is_Integer
                and axis not in masked
            ):
                # The first length wins whenever it isn't one. Its mask
                # also holds the result to one lane if all inputs are one.
                masks[dim] = target
                masked.add(axis)
            if target == length:
                continue
            lower = logical_bounds(env, length.expr).lower
            if lower > 1:
                continue
            singletons[dim] = length
            if masks[dim] == target:
                continue
            if length.width == 2 and lower >= 1 and dim not in widths:
                # The only non-singleton case already fills the backing.
                masks[dim] = None
            else:
                peer_mask.add(dim)
        result[pos] = _IndexLengths(tuple(masks), tuple(singletons), peer_mask, widths)
    return result


def _padded_iota_mask(
    state: CodegenState,
    index_position: int,
    masked: dict[int, set[int]],
    in_code: Callable[[torch.fx.Node], tuple[bool, ...] | None],
    broadcast: _IndexLengths | None = None,
) -> str | None:
    """Mask the padding lanes of a padded-iota index at the given position.

    ``hl.arange(start, end, step)`` with a static non-power-of-2 length is
    emitted as ``start + step * tl.arange(0, next_power_of_2(length))``, so the
    valid lanes of the index (and of anything computed lane-wise from it,
    such as the columns a load over it reads: ``cols = hl.load(idx,
    [hl.arange(100)])`` indexing ``hl.store(out, [i, cols], v)``) are the
    first ``length`` arange positions whatever ``start`` and ``step`` are.
    The mask compares those positions, not the index values, and has the
    index's own rank.

    Args:
        state: The codegen state containing fx_node information
        index_position: The position in the index list to check
        masked: For each dim of the index, the ids of the blocks whose masks
            the access takes at the output position that dim lies along
        in_code: Gives ``_dims_in_code`` of the index node.  It is called
            only for an index with padded lanes, so a caller with no other
            use for that walk keeps it, and its assertions, out of every
            kernel without a padded range; a caller that has asked for
            the other masks the index brings hands its answer on
        broadcast: The index's lengths after broadcasting shared axes.

    Returns:
        The mask expression if the index is a padded iota, None otherwise
    """
    index_node = _index_node(state, index_position)
    if not isinstance(index_node, torch.fx.Node):
        return None
    dims = codegen_padding(
        index_node, state.device_function, index=True, broadcast=broadcast
    )
    if dims is None or all(length is None for length in dims):
        return None
    val = index_node.meta.get("val")
    known = in_code(index_node)
    terms = [
        length if isinstance(length, str) else padded_lanes_mask(length, dim, len(dims))
        for dim, length in enumerate(dims)
        if isinstance(length, str)
        or length is not None
        and not (
            _dim_masks_its_padding(length, masked.get(dim, set()))
            if known is None or known[dim]
            else _size_names_a_masked_reduction_dim(state, val, dim, length)
        )
    ]
    return f"({' & '.join(terms)})" if terms else None


def _size_names_a_masked_reduction_dim(
    state: CodegenState, val: object, dim: int, length: int
) -> bool:
    """For a dim of the index ``val`` whose lanes the code is not known to
    have (``_dims_in_code``): whether the dim's size resolves to a reduction
    dim of the range's ``length`` that has a mask.

    Where the lowering laid the range's lanes out along another dim of the
    index, or the walk cannot say where they lie, the access has no axis on
    which a mask could follow them, and such a dim is left as it was: its
    term is written unless its size names such a reduction dim, and it
    brings no mask of its own block (``handle_broadcast_tensor``).
    """
    if not isinstance(val, torch.Tensor):
        return False
    env = CompileEnvironment.current()
    block_id = env.resolve_block_id(val.size(dim))
    if block_id is None:
        return False
    info = env.block_sizes[block_id]
    return (
        info.reduction
        and isinstance(info.size, (int, torch.SymInt))
        and env.known_equal(info.size, length)
        and state.codegen.mask_var(block_id) is not None
    )


def _dim_masks_its_padding(length: int, masked: set[int]) -> bool:
    """Whether the access masks the padding lanes of a dim of an index over a
    range of ``length`` elements already: ``masked`` are the blocks whose
    masks this access takes on the axis that the dim's lanes lie on, and
    one of them is a reduction dim of that length.  A subscript names a
    range's static extent by such a dim (``SubscriptIndexing.compute_shape``
    resolves the index's dims to it), and its block of 256 masks the lanes
    past 200 where its strategy is active.

    That mask and the range's own are the same lanes: both are ``lane <
    length`` over the padded extent on that axis, whatever the range's
    start and step are (they change the index's values, not which lanes
    hold elements).  A reduction dim of another length does not cover them,
    and neither does one of this length on another axis: a literal dim
    resolves to a reduction dim by its size, whatever the access takes
    along these lanes.  Index tensors that broadcast together share a dim
    of the value, which one of them types: a tile's index tensor that types
    it brings the tile's mask, which says nothing of the range's lanes.
    And an index tensor of several dims has an axis for each of them: the
    mask of one covers no lane of another.
    """
    env = CompileEnvironment.current()
    for block_id in masked:
        info = env.block_sizes[block_id]
        if (
            info.reduction
            and isinstance(info.size, (int, torch.SymInt))
            and env.known_equal(info.size, length)
        ):
            return True
    return False


def padded_lanes_mask(length: int, dim: int, ndim: int) -> str:
    """Triton's mask of the first ``length`` lanes, the elements, of a padded
    ``hl.arange`` along dim ``dim`` of an ``ndim``-dim value: it compares the
    lanes' positions, not their values."""
    return _lane_mask(next_power_of_2(length), str(length), dim, ndim)


def _lane_mask(width: int | str, length: str, dim: int, ndim: int) -> str:
    expand = (
        "[" + ", ".join(":" if d == dim else "None" for d in range(ndim)) + "]"
        if ndim > 1
        else ""
    )
    return f"(tl.arange(0, {width}) < {length}){expand}"


def _get_tile_with_offset_info(
    k: object, fx_node: torch.fx.Node | None, k_index: int
) -> TileWithOffsetInfo | None:
    """Check if the subscript at k_index has tile_with_offset metadata.

    Args:
        k: The subscript element (fake value)
        state: The codegen state containing the FX node
        k_index: The index of k in the subscript list
    """
    if fx_node is None:
        return None

    # Get the subscript list from the FX node's arguments
    # args[0] is the tensor, args[1] is the subscript list
    if len(fx_node.args) < 2:
        return None

    subscript_arg = fx_node.args[1]
    if not isinstance(subscript_arg, (list, tuple)):
        return None

    # Find the FX node corresponding to this subscript element
    if k_index >= len(subscript_arg):
        return None

    fx_subscript_node = subscript_arg[k_index]
    if not isinstance(fx_subscript_node, torch.fx.Node):
        return None

    # Check if this FX node has the tile_with_offset metadata
    meta = fx_subscript_node.meta.get("tile_with_offset")
    if meta is not None:
        return TileWithOffsetInfo(
            meta["block_id"],
            meta["offset"],
            meta.get("block_size"),
            meta.get("mask_offset"),
        )

    return None


def _resolve_codegen_block_id(state: CodegenState, block_id: int) -> int:
    env = CompileEnvironment.current()
    graph = state.fx_node.graph if state.fx_node is not None else None
    return env.resolve_codegen_block_id(block_id, state.codegen, graph)


def _feeds_matmul(load: torch.fx.Node | None) -> bool:
    """Whether a matmul of ``load``'s graph reads it as an operand, through
    ops of one tensor input (``trace_back_to_load``)."""
    if load is None:
        return False
    # device_ir_analysis imports this module.
    from ..language import memory_ops
    from .device_ir_analysis import matmul_operand_positions
    from .device_ir_analysis import trace_back_to_load

    positions = matmul_operand_positions()
    for node in load.graph.nodes:
        operands = positions.get(node.target) if node.op == "call_function" else None
        for index in operands or ():
            if (
                index < len(node.args)
                and trace_back_to_load(node.args[index], memory_ops.load) is load
            ):
                return True
    return False


def _unit_tile_dims(
    state: CodegenState,
    fake_tensor: torch.Tensor,
    subscript: list[object],
    extra_mask: ast.AST | None,
) -> frozenset[int]:
    """The dims of a load's result that a tile of block size 1 indexes, which
    the load can drop (``Backend.squeezes_unit_tile_loads``), for a load that
    a matmul operand reads.

    Such a tile's index is its offset, a scalar, and it needs no mask.  Only
    plain subscripts qualify: tile indices, slices, ints, scalars and
    ``None``, with a block shaped term left after the drop.  The load keeps
    its dims when it has an extra mask (shaped like the result), a tensor
    index, a jagged tile, a masked one-wide tile, a piece of a tile
    (epilogue subtiling), a one-wide tile of another strategy than
    ``NDTileStrategy`` (whose offset is the tile's start; a flattened tile
    has none), a size-1 tensor dim under a tile or slice (the result
    broadcasts it; a dynamic size is settled first, as the load's indexing
    does), an epilogue fusion's transform, or when no dim, or every dim,
    would be dropped.
    """
    from .tile_strategy import NDTileStrategy

    env = CompileEnvironment.current()
    if (
        not env.backend.squeezes_unit_tile_loads
        or extra_mask is not None
        or state.codegen.load_transform is not None
        or not _feeds_matmul(state.fx_node)
    ):
        return frozenset()
    output_size = SubscriptIndexing.compute_shape(fake_tensor, subscript, state)
    if len(state.tile_strategy.compact_shape(output_size)) != len(output_size):
        return frozenset()
    squeeze: set[int] = set()
    block_shaped = False
    output_idx = 0
    tensor_dim = 0
    for n, k in enumerate(subscript):
        if k is None:
            output_idx += 1
            continue
        if isinstance(k, torch.Tensor):
            return frozenset()
        size = fake_tensor.size(tensor_dim)
        tensor_dim += 1
        if isinstance(k, int):
            continue
        tile_info = _get_tile_with_offset_info(k, state.fx_node, n)
        if tile_info is not None:
            block_id = _resolve_codegen_block_id(state, tile_info.block_id)
            if tile_info.block_size is not None and not env.known_equal(
                tile_info.block_size,
                env.block_sizes[env.canonical_block_id(block_id)].var,
            ):
                return frozenset()
            # Before the size is compared with 1, as ``SubscriptIndexing``
            # settles it: a dynamic size-1 dim under a wider tile broadcasts.
            env.resolve_broadcast_dim(size, block_id, tile_info.offset)
        elif isinstance(k, torch.SymInt):
            origin = _block_size_origin(k)
            if origin is None:
                continue
            block_id = _resolve_codegen_block_id(state, origin.block_id)
            env.resolve_broadcast_dim(size, block_id)
        elif isinstance(k, slice):
            if not env.is_singleton_size(compute_slice_size(k, size)):
                if env.known_equal(size, 1):
                    return frozenset()
                block_shaped = True
            output_idx += 1
            continue
        else:
            return frozenset()
        if env.is_jagged_tile(block_id):
            return frozenset()
        if state.device_function.resolved_block_size(block_id) == 1:
            loops = state.codegen.active_device_loops.get(block_id)
            if (
                not loops
                or not isinstance(loops[-1].strategy, NDTileStrategy)
                or state.codegen.mask_var(block_id) is not None
            ):
                return frozenset()
            squeeze.add(output_idx)
        elif env.known_equal(size, 1):
            return frozenset()
        else:
            block_shaped = True
        output_idx += 1
    if (
        output_idx != len(output_size)
        or tensor_dim != fake_tensor.ndim
        or not squeeze
        or not block_shaped
    ):
        return frozenset()
    return frozenset(squeeze)


def _scalar_symint_can_codegen_as_scalar(k: torch.SymInt) -> bool:
    expr = _symint_expr(k)
    if not isinstance(expr, sympy.Expr):
        return False

    # Constants, including SymInts simplified to constants, are scalar offsets.
    if not expr.free_symbols:
        return True

    expr_to_origin = HostFunction.current().expr_to_origin
    for symbol in expr.free_symbols:
        if not isinstance(symbol, sympy.Symbol):
            return False
        # Every symbol must be known to DeviceFunction.sympy_expr(), otherwise
        # tensor descriptor lowering would fail when printing the scalar offset.
        origin_info = expr_to_origin.get(symbol)
        if origin_info is None:
            return False

        origin = origin_info.origin
        # BlockSizeOrigin represents a descriptor block extent, not a scalar
        # offset. Those symbols must use the block-size validation path above.
        if isinstance(origin, BlockSizeOrigin):
            return False
        if isinstance(origin, GridOrigin):
            # Exact GridOrigin (hl.grid()) and TileBeginOrigin (tile.begin)
            # already represent the loop offset. Other GridOrigin subclasses
            # such as tile.end/count/id need different math, so fall back.
            if type(origin) is GridOrigin or isinstance(origin, TileBeginOrigin):
                continue
            return False

        # Host-derived values (scalar args, tensor sizes, attributes/items) can
        # be lifted as scalar arguments. Device-derived values are not uniform
        # descriptor offsets.
        if not origin.is_host():
            return False

    return True


def _subscript_index_ast(state: CodegenState, position: int) -> ast.AST | None:
    indices = state.ast_args[1]
    if isinstance(indices, (list, tuple)) and isinstance(indices[position], ast.AST):
        return indices[position]
    return None


def _is_scalar_integer_tensor_index(index: torch.Tensor) -> bool:
    """Return whether ``index`` is a scalar offset, rather than a gather."""
    return index.ndim == 0 and index.dtype in (torch.int32, torch.int64)


def _unwrap_subgraph_placeholder(node: object) -> object:
    """Unwrap loop-invariant or branch subgraph captures to their outer FX node."""
    from ..language import _tracing_ops

    def strip_alias(value: object) -> object:
        while (
            isinstance(value, torch.fx.Node)
            and value.op == "call_function"
            and value.target
            in (
                _tracing_ops._new_var,
                torch.ops.aten.alias.default,
            )
        ):
            value = value.args[0]
        return value

    seen: set[torch.fx.Node] = set()
    while isinstance(node, torch.fx.Node) and node not in seen:
        seen.add(node)
        node = strip_alias(node)
        if not isinstance(node, torch.fx.Node):
            break
        if (captured := _captured_value(node)) is not None:
            outer, update = captured
            if update is None or strip_alias(update) is node:
                node = outer
                continue
        break
    return node


def _contiguous_integer_tensor_index(
    index: torch.Tensor, node: object
) -> _ContiguousIntegerTensorIndex | None:
    """Recognize a contiguous index vector and retain its scalar base.

    The returned terms describe the base of ``arange(extent) + base``.  Keeping
    this structural proof independent of codegen lets dependency analysis and
    tensor-descriptor lowering use the same definition of contiguity.
    """
    if index.ndim != 1 or index.dtype not in (torch.int32, torch.int64):
        return None

    def is_scalar(value: object) -> bool:
        if isinstance(value, (int, torch.SymInt)):
            return True
        if isinstance(value, torch.fx.Node):
            fake = value.meta.get("val")
            return isinstance(fake, (int, torch.SymInt)) or (
                isinstance(fake, torch.Tensor) and fake.ndim == 0
            )
        return False

    from ..language import view_ops

    index_dtype = iota_dtype = index.dtype

    def visit(
        value: object,
    ) -> tuple[tuple[int, object, torch.dtype, torch.fx.Node], ...] | None:
        nonlocal iota_dtype
        value = _unwrap_subgraph_placeholder(value)
        if not isinstance(value, torch.fx.Node):
            return None
        fake = value.meta.get("val")
        # The dtype of the vector this node computes.
        dtype = fake.dtype if isinstance(fake, torch.Tensor) else index_dtype
        if (
            value.target is view_ops.subscript
            and isinstance(index := value.args[1], (list, tuple))
            and all(i is None or i == slice(None) for i in index)
        ):
            # Unit dims only (``iota[None, :]``): the same elements in order.
            return visit(value.args[0])
        if value.target is torch.ops.prims.iota.default:
            if value.kwargs.get("step", 1) != 1:
                return None
            start = value.kwargs.get("start", 0)
            iota_dtype = dtype
            return () if start == 0 else ((1, start, dtype, value),)
        if value.target in (
            torch.ops.aten.add.Tensor,
            torch.ops.aten.add.Scalar,
            operator.add,
        ):
            if value.kwargs.get("alpha", 1) != 1:
                return None
            left, right = value.args[:2]
            if (terms := visit(left)) is not None and is_scalar(right):
                return (*terms, (1, right, dtype, value))
            if (terms := visit(right)) is not None and is_scalar(left):
                return (*terms, (1, left, dtype, value))
            return None
        if value.target in (
            torch.ops.aten.sub.Tensor,
            torch.ops.aten.sub.Scalar,
            operator.sub,
        ):
            if value.kwargs.get("alpha", 1) != 1:
                return None
            left, right = value.args[:2]
            if (terms := visit(left)) is not None and is_scalar(right):
                return (*terms, (-1, right, dtype, value))
            return None
        if value.target is torch.ops.prims.convert_element_type.default:
            source = value.args[0]
            source_fake = (
                source.meta.get("val") if isinstance(source, torch.fx.Node) else None
            )
            target_fake = value.meta.get("val")
            if not (
                isinstance(source_fake, torch.Tensor)
                and isinstance(target_fake, torch.Tensor)
                and source_fake.dtype in (torch.int32, torch.int64)
                and target_fake.dtype in (torch.int32, torch.int64)
                and torch.iinfo(target_fake.dtype).bits
                >= torch.iinfo(source_fake.dtype).bits
            ):
                return None
            return visit(source)
        return None

    terms = visit(node)
    extent = index.size(0)
    if terms is None or not isinstance(extent, (int, torch.SymInt)):
        return None
    return _ContiguousIntegerTensorIndex(
        extent,
        iota_dtype,
        tuple((sign, term) for sign, term, _, _ in terms),
        tuple(dtype for _, _, dtype, _ in terms),
        tuple(node for _, _, _, node in terms),
    )


def _reads_masked_lanes(load: torch.fx.Node) -> bool:
    """Whether a reduction or a dot reads the lanes of ``load`` that its mask leaves
    out, and counts on 0 there: ``remove_unnecessary_masking`` took their own mask
    away.  That of ``x[tile, :17].amax(-1)`` stays, and a store has its own."""
    from ..language._tracing_ops import _mask_to

    if "masked_value" not in load.meta:
        return False
    seen: set[torch.fx.Node] = set()
    pending = [*load.users]
    while pending:
        user = pending.pop()
        if (
            user in seen
            or user.target is _mask_to
            or memory_write_target(user) is not None
        ):
            continue
        seen.add(user)
        if torch.Tag.pointwise not in getattr(user.target, "tags", ()):
            return True
        pending.extend(user.users)
    return False


def masks_contiguous_index_lanes(
    state: CodegenState,
    fake_tensor: torch.Tensor,
    subscript: list[object],
    *,
    for_store: bool,
) -> bool:
    """Whether the access being lowered must leave alone lanes of a
    contiguous index vector of ``subscript`` that a descriptor's box would
    take: lanes that the pointer path masks, those past the extent of the
    tile whose block sizes the vector (``hl.arange(tile.block_size)`` in a
    loop whose last tile is partial) and the padding of a padded iota
    (``_padded_iota_mask``). A store would write them. A load holds the
    tensor's data in them, which matters where its masked lanes are read (a
    reduction or dot operand takes 0 there).

    A tile's own lanes along a dim that its loop ends with
    (``_tile_lanes_end_with_dim``) are left to the box: their masked lanes
    lie past the tensor's end, where the descriptor's bounds drop them."""
    if not (for_store or state.fx_node is None or "masked_value" in state.fx_node.meta):
        return False
    env = CompileEnvironment.current()
    sizes = collections.deque(fake_tensor.size())
    for position, k in enumerate(subscript):
        size = None if k is None else sizes.popleft()
        if not (
            isinstance(k, torch.Tensor)
            and k.ndim == 1
            and (info := _contiguous_integer_tensor_index_at(state, k, position))
            is not None
        ):
            continue
        assert size is not None
        block_id = env.resolve_block_id(k.size(0))
        if block_id is not None and any(
            state.codegen.mask_var(block) is not None
            and not _tile_lanes_end_with_dim(
                state, info, block, size, for_store=for_store
            )
            # The loop that binds the block now, for a size named by an alias.
            for block in {block_id, _resolve_codegen_block_id(state, block_id)}
        ):
            return True
        if _padded_iota_mask(state, position, {}, _dims_in_code) is not None:
            return True
    return False


def _tile_lanes_end_with_dim(
    state: CodegenState,
    info: _ContiguousIntegerTensorIndex,
    block: int,
    size: int | torch.SymInt,
    *,
    for_store: bool,
) -> bool:
    """Whether the vector ``info`` is the lanes of ``block``'s tile, as
    ``tile.begin + hl.arange(tile.block_size)`` writes them, along a dim of
    ``size`` that the tile's loop ends with: the lanes that the tile's mask
    turns off are then those past the tensor's end, as for the tile itself
    (``BlockedSubscriptIndexing.is_supported``, ``tile_overruns_loop``)."""
    from ..language.tile_ops import tile_begin

    env = CompileEnvironment.current()
    if env.is_jagged_tile(block) or len(info.base_terms) != 1:
        return False
    sign, term = info.base_terms[0]
    term = _unwrap_subgraph_placeholder(term)
    if not (
        sign == 1
        and isinstance(term, torch.fx.Node)
        and term.target is tile_begin
        and isinstance(tile := term.args[0], torch.fx.Node)
        and (tile_block := env.resolve_block_id(tile.meta.get("val"))) is not None
        and _resolve_codegen_block_id(state, tile_block)
        == _resolve_codegen_block_id(state, block)
    ):
        return False
    loops = state.codegen.active_device_loops.get(
        _resolve_codegen_block_id(state, block)
    )
    loop = loops[-1].block_id_to_info.get(block) if loops else None
    if loop is None:
        return False
    return loop.is_end_matching_keyed(size) if for_store else loop.is_end_matching(size)


def _contiguous_integer_tensor_index_at(
    state: CodegenState, index: torch.Tensor, position: int
) -> _ContiguousIntegerTensorIndex | None:
    """Return a proven contiguous index at one subscript position.

    Tensor descriptors need one scalar offset per source dimension.  An index
    produced as ``iota + scalar`` denotes exactly such a rectangular block; the
    scalar may be device-produced (for example, a routed expert offset).
    """
    if state.fx_node is None or len(state.fx_node.args) < 2:
        return None
    indices = state.fx_node.args[1]
    if not isinstance(indices, (list, tuple)) or position >= len(indices):
        return None
    return _contiguous_integer_tensor_index(index, indices[position])


def _resolve_node_ast(
    state: CodegenState, value: torch.fx.Node, *, direct_index: bool = True
) -> ast.AST | None:
    """Resolve an FX node (unwrapping invariant subgraph placeholders) to its AST."""
    unwrapped = _unwrap_subgraph_placeholder(value)
    target = unwrapped if isinstance(unwrapped, torch.fx.Node) else value
    raw_target = state.env.get(target)
    if isinstance(raw_target, ast.AST):
        result: ast.AST = raw_target
    else:
        outer_result: ast.AST | None = None
        found, recorded = state.codegen.codegen_result_for_node(target)
        if found and isinstance(recorded, ast.AST):
            outer_result = recorded
        elif target.op == "placeholder":
            # A placeholder of an enclosing graph has no recorded result: its
            # value is the copy ``codegen_call_with_graph`` assigned on entry
            # to that graph (``x_copy = x``), recorded as owned by the
            # placeholder. Each copy gets a fresh name that nothing reassigns
            # (SSA), so the last one's target names the value in that body.
            owned = state.codegen.statements_owned_by_node(target)
            if (
                owned
                and isinstance(assign := owned[-1][1], ast.Assign)
                and len(assign.targets) == 1
                and isinstance(assigned_name := assign.targets[0], ast.Name)
            ):
                outer_result = expr_from_string(assigned_name.id)

        if outer_result is not None:
            active_stmt_ids = {id(stmts) for stmts in state.codegen.statements_stack}
            pending = [target]
            seen: set[torch.fx.Node] = set()
            while pending:
                curr = pending.pop()
                if curr in seen:
                    continue
                seen.add(curr)
                owned = state.codegen.statements_owned_by_node(curr)
                if owned:
                    if not any(id(body) in active_stmt_ids for body, _ in owned):
                        return None
                else:
                    pending.extend(curr.all_input_nodes)
            result = outer_result
        elif isinstance(raw_value := state.env.get(value), ast.AST):
            result = raw_value
        else:
            return None

    fake = target.meta.get("val")
    if isinstance(fake, torch.Tensor) and fake.ndim == 0:
        return _scalar_tensor_index_ast(state, fake, result, direct_index=direct_index)
    return result


def _contiguous_integer_tensor_index_base(
    state: CodegenState, info: _ContiguousIntegerTensorIndex
) -> ast.AST | None:
    """The first element of an index accepted by the proof above."""

    def scalar_ast(
        value: object, dtype: torch.dtype, node: torch.fx.Node
    ) -> ast.AST | None:
        # ``rows + 8 * math.floor(e * m)`` of a float tunable ``e`` and an int ``m``
        # gets a product in fp64 beside the fp32 one of the scalar:
        #     mul_1 = 8 * triton_helpers.rounding_to_int(tl.cast(e * (m + 0.0), ...
        #     config_value = tl.full([], e, tl.float64) * tl.cast(m, tl.float64)
        # A box at ``mul_1`` has row 16 where the index has row 8 (e = 1 - 2**-30, m = 2).
        exchanged = state.device_function.exchanged_operands.get(node, {})
        if isinstance(value, torch.fx.Node) and value in exchanged:
            return cast_ast(exchanged[value], dtype)
        result: ast.AST | None = None
        fake = None
        if isinstance(value, torch.SymInt):
            result = expr_from_string(state.device_function.literal_expr(value))
        elif isinstance(value, torch.fx.Node):
            # The scalar is an arithmetic operand of the proven integer
            # index (an iota plus a Boolean also has integer dtype).
            result = _resolve_node_ast(state, value, direct_index=False)
            fake = value.meta.get("val")
        if result is None or (isinstance(fake, torch.Tensor) and fake.dtype == dtype):
            return result
        # (Also an int: Triton types an int argument by its value, and has a tile's
        # offset as int32.)
        return cast_ast(result, dtype)

    # The scalars in the order the index adds them, each in the dtype of the vector that
    # it is added to: a wider one wraps to it, and two int8 scalars beside an int32 range
    # are summed in int32 (Triton would add them in int8). Python does not wrap: without
    # that, ``rows + 2147483640 + 2147483640 + 16`` of an int32 range, which is ``rows``,
    # has its box at row 4294967296.
    #
    # The sum starts at the range's first element: 0, or in the rolled loop of its
    # reduction dim the chunk that the iteration has. With
    # ``rows = hl.arange(x[:, t].size(0))``, part[rows - 32, t] is
    #     index_0 = tl.cast(roffset_1, tl.int32) - 32
    #     part_desc.load([index_0, offset_0])
    # (``proves_multiple`` of the terms alone still answers for the sum: a chunk
    # is a box, a power of two that is 16 bytes or more in the contiguous dim.)
    dtype = info.iota_dtype
    result: ast.AST = ast.Constant(value=0)
    block = state.codegen.range_reduction_block(info.extent)
    if block is not None and (offset := state.codegen.offset_var(block)) != "0":
        result = cast_ast(expr_from_string(offset), dtype)
    for (sign, value), term_dtype, node in zip(
        info.base_terms, info.term_dtypes, info.term_nodes, strict=True
    ):
        if term_dtype != dtype and not isinstance(result, ast.Constant):
            result = cast_ast(result, term_dtype)
        dtype = term_dtype
        if isinstance(value, int):
            if isinstance(result, ast.Constant):
                total = cast("int", result.value) + sign * value
                result = ast.Constant(value=wrapped_integer(total, dtype))
                continue
            # (Triton refuses ``s - 2147483648`` of an int32 ``s``.)
            term: ast.AST | None = ast.Constant(value=wrapped_integer(value, dtype))
        else:
            term = scalar_ast(value, dtype, node)
        if term is None:
            return None
        result = expr_from_string(
            "({result} + {term})" if sign == 1 else "({result} - {term})",
            result=result,
            term=term,
        )
    return result


def _lanes_ahead_of_a_wrap(
    state: CodegenState, info: _ContiguousIntegerTensorIndex, width: int
) -> ast.AST | None:
    """How many lanes of a box of ``width`` lie ahead of the one where the int32 part of
    its index wraps; None if none can, or if it changes nothing.

    With ``start[0]`` of 2**31 - 4, ``(rows + start[0]).to(torch.int64) - 2147483648`` has
    the rows -4 to -1 and then -2**32 to -2**32 + 3, where the box has 0 to 3::

        2147483648 - tl.cast(start, tl.int64)  # 4

    Without a scalar behind the widening all of them lie outside of the tensor, as those
    of the box do."""
    narrow = info.term_dtypes.count(torch.int32)
    if narrow in (0, len(info.term_dtypes)) or all(
        proves_multiple(state, term, width) for _, term in info.base_terms[:narrow]
    ):
        return None
    start = _contiguous_integer_tensor_index_base(
        state,
        info._replace(
            base_terms=info.base_terms[:narrow],
            term_dtypes=info.term_dtypes[:narrow],
            term_nodes=info.term_nodes[:narrow],
        ),
    )
    assert start is not None
    if isinstance(start, ast.Constant):
        ahead = (1 << 31) - cast("int", start.value)
        return ast.Constant(value=ahead) if ahead < width else None
    return expr_from_string("2147483648 - {start}", start=cast_ast(start, torch.int64))


def _integer_scalar_wider_than(value: object, dtype: torch.dtype) -> bool:
    """Whether ``value`` is a 0-d integer tensor of more bits than the integer
    ``dtype`` of a vector it is combined with, which PyTorch narrows to
    ``dtype`` (``arange(n, dtype=int32) + int64_scalar`` is int32)."""
    fake = value.meta.get("val") if isinstance(value, torch.fx.Node) else None
    return (
        isinstance(fake, torch.Tensor)
        and is_integer_dtype(fake.dtype)
        and fake.dtype != torch.bool
        and is_integer_dtype(dtype)
        and torch.iinfo(fake.dtype).bits > torch.iinfo(dtype).bits
    )


def _resolve_configured_extent(
    extent: int | torch.SymInt, config: Config
) -> int | None:
    if isinstance(extent, int):
        return extent
    expression = _symint_expr(extent)
    if expression is None:
        return None
    substitutions: dict[sympy.Symbol, sympy.Integer] = {}
    for symbol in expression.free_symbols:
        origin = _block_size_origin(symbol)
        if origin is None:
            return None
        value = (
            CompileEnvironment.current()
            .block_sizes[origin.block_id]
            .from_config(config)
        )
        if not isinstance(value, int):
            return None
        substitutions[symbol] = sympy.Integer(value)  # pyrefly: ignore[unsupported-operation]
    result = expression.xreplace(substitutions)
    return int(result) if result.is_Integer else None


def concrete_extents(shape: Iterable[int | torch.SymInt]) -> list[int]:
    """``shape``'s extents under this config: configured block sizes, else size hints."""
    env = CompileEnvironment.current()
    config = DeviceFunction.current().config
    return [
        size
        if (size := _resolve_configured_extent(d, config)) is not None
        else env.size_hint(d)
        for d in shape
    ]


def proves_multiple(state: CodegenState, value: object, divisor: int) -> bool:
    """Prove a scalar base a multiple of ``divisor``, including across captures."""
    from ..language.tile_ops import tile_begin

    def concrete_int(operand: object) -> int | None:
        val = operand.meta.get("val") if isinstance(operand, torch.fx.Node) else operand
        if isinstance(val, bool):
            return None
        if isinstance(val, (int, torch.SymInt)):
            return _resolve_configured_extent(val, state.device_function.config)
        return None

    if divisor == 1:
        return True
    value = _unwrap_subgraph_placeholder(value)
    if (resolved := concrete_int(value)) is not None:
        return resolved % divisor == 0
    if not isinstance(value, torch.fx.Node):
        return False
    if (
        value.target
        in (
            operator.add,
            operator.sub,
            torch.ops.aten.add.Tensor,
            torch.ops.aten.sub.Tensor,
        )
        and value.kwargs.get("alpha", 1) == 1
    ):
        return all(proves_multiple(state, term, divisor) for term in value.args[:2])
    if value.target in (
        operator.mul,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.mul.Scalar,
    ):
        for factor, other in (value.args[:2], value.args[:2][::-1]):
            if (resolved := concrete_int(factor)) is not None:
                return proves_multiple(
                    state, other, divisor // math.gcd(divisor, resolved)
                )
        # A product is a multiple of whatever divides one of its factors.
        return any(proves_multiple(state, factor, divisor) for factor in value.args[:2])
    if (
        value.target in (operator.floordiv, torch.ops.aten.floor_divide.default)
        and (quotient := concrete_int(value.args[1])) is not None
        and quotient > 0
    ):
        # a // q is a multiple of d when a is a multiple of q * d (exact).
        return proves_multiple(state, value.args[0], divisor * quotient)
    if value.target is tile_begin and isinstance(arg := value.args[0], torch.fx.Node):
        env = CompileEnvironment.current()
        if (block := env.resolve_block_id(arg.meta.get("val"))) is not None:
            block = _resolve_codegen_block_id(state, block)
            width = env.block_sizes[block].from_config(state.device_function.config)
            if loops := state.codegen.active_device_loops.get(block):
                info = loops[-1].block_id_to_info.get(block)
                return (
                    isinstance(width, int)
                    and width % divisor == 0
                    and info is not None
                    and info.begin_expr is not None
                    and env.known_multiple(info.begin_expr, divisor)
                )
    return False


def _aligned_loop_start(state: CodegenState, tile: torch.SymInt, divisor: int) -> bool:
    """Prove the lower bound of a bare tile, e.g. a parent tile's begin."""
    from ..language._tracing_ops import _for_loop
    from .device_ir import ForLoopGraphInfo
    from .device_ir import control_flow_parent_entries

    origin = _block_size_origin(tile)
    if origin is None or state.fx_node is None:
        return False
    df = state.device_function
    loop = df.graph_info(state.fx_node.graph)
    if not isinstance(loop, ForLoopGraphInfo) or origin.block_id not in loop.block_ids:
        return False
    parent, _ = control_flow_parent_entries(df.graph_infos())[loop.graph_id]
    if parent.target is not _for_loop:
        return False
    starts = cast("list[object]", parent.args[1])
    return proves_multiple(
        state, starts[loop.block_ids.index(origin.block_id)], divisor
    )


def _origin_multiple(
    state: CodegenState, k: object, pos: int, width: int, divisor: int
) -> bool:
    """Whether a box origin (subscript ``k`` at position ``pos``, box ``width``)
    is a multiple of ``divisor``: a tile advancing by the configured width from
    a proven start, or an integer-tensor index whose base terms are."""
    if (
        width % divisor == 0
        and isinstance(k, torch.SymInt)
        and _aligned_loop_start(state, k, divisor)
    ):
        return True
    info = (
        _contiguous_integer_tensor_index_at(state, k, pos)
        if isinstance(k, torch.Tensor)
        else None
    )
    return info is not None and all(
        proves_multiple(state, term, divisor) for _, term in info.base_terms
    )


def _whole_box_contiguous_axis(
    state: CodegenState,
    indexing: BlockedSubscriptIndexing,
    subscript: list[object],
) -> tuple[int, set[int]] | None:
    """Return ``(contiguous_axis, unproven_axes)`` when every unproven axis of
    ``indexing`` starts at a whole-box multiple and its contiguous axis is
    16-byte aligned; otherwise ``None``."""
    tensor = indexing.base
    layout = CompileEnvironment.current().tensor_descriptor_layout_signature(tensor)
    assert layout is not None and layout[0] is not None
    contiguous = layout[0]
    unknown = set(range(tensor.ndim)) - indexing.proven_descriptor_axes
    subs = [(n, k) for n, k in enumerate(subscript) if k is not None]
    for dim, ((pos, k), width) in enumerate(
        zip(subs, concrete_extents(indexing.block_shape), strict=True)
    ):
        divisor = width if dim in unknown else 1
        if dim == contiguous and dim not in indexing.aligned_descriptor_axes:
            divisor = max(divisor, 16 // tensor.element_size())
        if divisor != 1 and not _origin_multiple(state, k, pos, width, divisor):
            return None
    return contiguous, unknown


def whole_box_origins_aligned(
    state: CodegenState,
    indexing: BlockedSubscriptIndexing,
    subscript: list[object],
) -> bool:
    """Pure check for whether every unproven axis of ``indexing`` starts at a
    whole-box multiple and its contiguous axis is 16-byte aligned."""
    return _whole_box_contiguous_axis(state, indexing, subscript) is not None


def whole_box_descriptor(
    state: CodegenState,
    indexing: BlockedSubscriptIndexing,
    subscript: list[object],
    dynamic_bound_vars: Mapping[int, tuple[str, str]] | None = None,
) -> bool:
    """Whether a descriptor access needs no guard: true when every axis whose
    range is unproven has its origin at a whole-box multiple (a negative origin
    then misses the tensor entirely) and the contiguous origin is aligned. A
    box that may be dead then gets an aligned out-of-bounds origin instead
    (``tl.where``), which TMA zero-fills (a store or atomic writes nothing
    there), so the access has no branch. A ring load requires this (it cannot
    switch to a pointer load); another access takes it when it holds, else the
    guarded TMA and pointer arms."""
    aligned = _whole_box_contiguous_axis(state, indexing, subscript)
    if aligned is None:
        return False
    contiguous, unknown = aligned
    tensor = indexing.base
    if predicate := indexing.descriptor_box_live(state, dynamic_bound_vars):
        # Descriptor extents fit int32. One past a non-contiguous axis is a
        # representable, aligned OOB box even if the contiguous extent is INT_MAX.
        outer = 1 if contiguous == 0 else 0
        live = state.codegen.lift(
            expr_from_string(predicate), dce=True, prefix="box_live"
        )
        for dim in unknown | {outer}:
            miss = (
                state.device_function.tensor_size(tensor, dim).name
                if dim == outer
                else "0"
            )
            indexing.offsets[dim] = (
                f"tl.where({live.id}, {indexing.offsets[dim]}, {miss})"
            )
    return True


def _tensor_dimension_fits_int32(size: int | torch.SymInt) -> bool:
    """Prove that a descriptor dimension and its coordinates fit int32."""
    if isinstance(size, int):
        return size < 2**31
    expression = _symint_expr(size)
    return expression is not None and CompileEnvironment.current().known_nonnegative(
        sympy.Integer(2**31 - 1) - expression
    )


def _scalar_tensor_index_ast(
    state: CodegenState,
    index: torch.Tensor,
    index_ast: ast.AST,
    *,
    direct_index: bool = True,
) -> ast.AST:
    if isinstance(index_ast, ast.Name) and state.codegen.is_host_tensor_placeholder(
        index_ast.id
    ):
        if direct_index and not is_integer_dtype(index.dtype):
            raise exc.InvalidIndexingType(
                f"a scalar tensor with dtype {index.dtype}; "
                "scalar tensor indices must have an integer dtype"
            )
        tensor_name = state.device_function.tensor_arg(index).name
        index_ast = expr_from_string(
            CompileEnvironment.current().backend.scalar_tensor_index_expr(tensor_name)
        )
    return index_ast


def _scalar_tensor_index_expr(
    state: CodegenState, index: torch.Tensor, index_ast: ast.AST
) -> str:
    return state.codegen.lift(
        _scalar_tensor_index_ast(state, index, index_ast), dce=True, prefix="index"
    ).id


def _indexer_in_index_dtype(
    state: CodegenState, index: torch.Tensor, index_var: str, dtype: str
) -> str:
    """``index_var``, the value of the tensor indexer ``index``, in the
    subscript's index type ``dtype``, as a tile's indices are created: an
    integer indexer narrower than the kernel's index dtype (a slot loaded
    from an int32 table into an int64-indexed kernel) would otherwise be
    scaled by its stride in its own width and wrap."""
    env = CompileEnvironment.current()
    if (
        index.dtype == torch.bool
        or not is_integer_dtype(index.dtype)
        or torch.iinfo(index.dtype).bits >= torch.iinfo(env.index_dtype).bits
    ):
        return index_var
    return state.codegen.lift(
        expr_from_string(env.backend.cast_expr(index_var, dtype)), prefix="index"
    ).id


def _in_warp_specialized_loop(state: CodegenState) -> bool:
    return in_warp_specialized_loop(
        state.device_function, state.codegen, requested=False
    )


def in_warp_specialized_loop(
    device_function: DeviceFunction, codegen: GenerateAST, *, requested: bool
) -> bool:
    """Whether an active loop warp-specializes with Triton (or, ``requested``,
    by its config, whichever backend implements it)."""
    config = device_function.config
    specialized = (
        config.range_warp_specializes
        if requested
        else CompileEnvironment.current().backend.range_warp_specializes(config)
    )
    return any(
        loops
        and CompileEnvironment.current().config_spec.range_warp_specialize.config_get(
            specialized, block_idx, None
        )
        for block_idx, loops in codegen.active_device_loops.items()
    )


def _has_active_codegen_block(state: CodegenState, block_idx: int) -> bool:
    loops = state.codegen.active_device_loops.get(block_idx)
    return bool(loops)


def _inactive_slice_index_expr(
    state: CodegenState,
    block_idx: int,
    size: int | torch.SymInt,
    dtype: str,
) -> tuple[str, str | None]:
    env = CompileEnvironment.current()
    block_size = env.block_sizes[env.canonical_block_id(block_idx)].from_config_assert(
        state.device_function.config
    )
    block_size_expr = state.device_function.literal_expr(block_size)
    index_expr = env.backend.arange_index_expr(block_size_expr, dtype)
    size_expr = state.device_function.literal_expr(size)
    return index_expr, f"({index_expr} < {size_expr})"


def _size_one_slice_index(start_expr: str, expand: str, dtype: str) -> str:
    """The index of a one-element slice: its start, as a one-element index
    vector when ``expand`` places it among the other output dims (a literal
    start cannot be subscripted)."""
    if not expand:
        return start_expr
    env = CompileEnvironment.current()
    return f"({start_expr} + {env.backend.arange_index_expr('1', dtype)}){expand}"


class IndexingStrategy:
    def codegen_load(
        self,
        state: CodegenState,
        fake_tensor: torch.Tensor,
        subscript: list[object],
        extra_mask: ast.AST | None,
        eviction_policy: ast.AST | None,
        cache_modifier: ast.AST | None,
    ) -> ast.AST:
        raise NotImplementedError

    def codegen_store(
        self,
        state: CodegenState,
        fake_tensor: torch.Tensor,
        subscript: list[object],
        value: ast.AST,
        extra_mask: ast.AST | None,
        cache_modifier: ast.AST | None,
    ) -> ast.AST:
        raise NotImplementedError

    def codegen_atomic(
        self,
        op: str,
        state: CodegenState,
        fake_tensor: torch.Tensor,
        subscript: list[object],
        value: ast.AST,
        sem: ast.AST,
        extra_mask: ast.AST | None = None,
    ) -> ast.AST:
        raise NotImplementedError

    @staticmethod
    def select(indexing_literal: IndexingLiteral) -> IndexingStrategy:
        if indexing_literal == "pointer":
            return PointerIndexingStrategy()
        if indexing_literal == "tensor_descriptor":
            return TensorDescriptorIndexingStrategy()
        if indexing_literal == "block_ptr":
            if not CompileEnvironment.current().backend.supports_block_ptr_indexing():
                # Triton >= 3.9 and Gluon have no block pointers; keep configs
                # that name them working by lowering them as pointer indexing.
                global _warned_block_ptr_fallback
                if not _warned_block_ptr_fallback:
                    _warned_block_ptr_fallback = True
                    warning(exc.BlockPtrIndexingUnavailable)
                return PointerIndexingStrategy()
            return BlockPtrIndexingStrategy()
        raise RuntimeError(
            f"Invalid indexing strategy: {indexing_literal!r}, "
            "must be one of 'pointer', 'tensor_descriptor', 'block_ptr'"
        )


class _PointerLoadContiguity:
    """Derive ``tl.max_contiguous`` for a narrow blocked-gather pattern.

    This targets scale-buffer layouts such as NVFP4 SWIZZLE_32_4_4, where the
    gather is blocked-contiguous but Triton sees only pointer arithmetic.

    Allowlist:
    - Triton pointer loads from a 1-D stride-1 tensor.
    - One computed integer gather index built from tile indices, constants,
      broadcasts, ``+``, ``-``, constant ``*``, ``//``, ``%``, ``>> const``,
      and ``& (2**k - 1)``.
    - Constant block sizes and constant tile begins. Tile indices are evaluated
      as ``begin + arange(block)`` for program 0.
    - Uniform scalar terms that do not shift a run-varying floor/rem boundary.

    Blocklist:
    - Stores/atomics, non-pointer indexing, and multi-index gathers.
    - Data-dependent or float indices, non-constant divisors, products of two
      index terms, symbolic begins, arbitrary bitwise ops, and cross-axis
      modulo patterns.
    - Scalar, full-tile, or non-vector-width runs.

    For modulo terms that vary along the run axis, the divisor must divide the
    run extent. That keeps later program IDs from changing the run shape measured
    in program 0.
    """

    # Byte widths worth asserting as vector runs.
    _USEFUL_RUN_BYTES: ClassVar[tuple[int, ...]] = (4, 8, 16)
    # Aten integer ops allowed in the gather index.
    _ADD: ClassVar[set[str]] = {
        "add",
        "add.Tensor",
        "add.Scalar",
        "sub",
        "sub.Tensor",
        "sub.Scalar",
    }
    _MUL: ClassVar[set[str]] = {"mul", "mul.Tensor", "mul.Scalar"}
    _DIV: ClassVar[set[str]] = {
        "div.Tensor_mode",
        "floor_divide",
        "remainder",
        "remainder.Scalar",
        "remainder.Tensor",
    }
    _RSHIFT: ClassVar[set[str]] = {"__rshift__.Scalar", "rshift"}
    _BITWISE_AND: ClassVar[set[str]] = {"bitwise_and.Scalar", "and_"}

    def __init__(
        self,
        state: CodegenState,
        fake_tensor: torch.Tensor,
        subscript: list[object],
    ) -> None:
        self.state = state
        self.fake_tensor = fake_tensor
        self.subscript = subscript
        self.extents: dict[torch.fx.Node, int] = {}
        self.begins: dict[torch.fx.Node, int] = {}
        self._cache: dict[torch.fx.Node, object] = {}
        self._unknown_scalars: set[torch.fx.Node] = set()

    def derive(self) -> list[int] | None:
        """Return a per-result-dim ``tl.max_contiguous`` list, or None to emit nothing."""
        index_node = self._gather_index_node()
        if index_node is None:
            return None

        # Allowlisted expression shape plus every floor/rem site.
        tiles: set[torch.fx.Node] = set()
        divisions: list[tuple[int, object]] = []
        if not self._walk(index_node, tiles, divisions) or not tiles:
            return None
        if not self._resolve_extents(tiles):
            return None

        rank = len(
            SubscriptIndexing.compute_shape(
                self.fake_tensor, self.subscript, self.state
            )
        )
        if rank == 0:
            return None

        # Evaluate the candidate index with real integer tensors.
        from torch._subclasses.fake_tensor import unset_fake_temporarily

        with unset_fake_temporarily():
            offset = self._eval(index_node)
            if not isinstance(offset, torch.Tensor) or offset.ndim != rank:
                return None
            run_extent = offset.shape[-1]
            for divisor, dividend in divisions:
                if not self._run_axis_safe(divisor, dividend, offset, run_extent):
                    return None
            k = self._max_run(offset.to(torch.int64))

        # Blocklist hints that are scalar, already full-tile, or not vector-sized.
        if not (2 <= k < run_extent):
            return None
        if k * self.fake_tensor.element_size() not in self._USEFUL_RUN_BYTES:
            return None

        contiguity = [1] * rank
        contiguity[-1] = k
        return contiguity

    def _run_axis_safe(
        self, divisor: int, dividend: object, offset: torch.Tensor, run_extent: int
    ) -> bool:
        """Can one floor/rem site reuse the program-0 run for all programs?"""
        val = self._eval(dividend)
        if not isinstance(val, torch.Tensor):
            return True
        flat = val.broadcast_to(offset.shape).reshape(-1, run_extent)
        varies_run = run_extent > 1 and not torch.equal(flat[:, 1:], flat[:, :-1])
        if not varies_run:
            return True
        if self._has_unknown_scalar(dividend):
            return False
        varies_other = not torch.equal(flat, flat[:1].expand_as(flat))
        return not varies_other and run_extent % divisor == 0

    def _gather_index_node(self) -> torch.fx.Node | None:
        """The single computed index of a 1-D stride-1 advanced-indexing gather."""
        # Plain affine loads are already handled by Triton's AxisInfo.
        if not any(isinstance(k, torch.Tensor) for k in self.subscript):
            return None
        # The proof is on the index, so the tensor stride must be 1.
        if (
            self.fake_tensor.ndim != 1
            or self._const_int(self.fake_tensor.stride(0)) != 1
        ):
            return None
        fx_node = getattr(self.state, "fx_node", None)
        if fx_node is None or len(fx_node.args) < 2:
            return None
        index_args = fx_node.args[1]
        if not isinstance(index_args, (list, tuple)):
            return None
        idx_nodes = [a for a in index_args if isinstance(a, torch.fx.Node)]
        if len(idx_nodes) != 1:  # v1: single computed index
            return None
        return idx_nodes[0]

    def _resolve_extents(self, tiles: set[torch.fx.Node]) -> bool:
        """Resolve constexpr block sizes and begins for tile-index leaves."""
        env = CompileEnvironment.current()
        active_loops = self.state.codegen.active_device_loops
        for ti in tiles:
            val = ti.meta.get("val")
            if not isinstance(val, torch.Tensor) or val.ndim < 1:
                return False
            bid = env.get_block_id(val.size(0))
            if bid is None:
                return False
            loops = active_loops.get(bid)
            info = loops[-1].block_id_to_info.get(bid) if loops else None
            if info is None:
                return False
            begin = info.begin_expr
            # Blocklist symbolic begins; the proof evaluates a concrete program-0 tile.
            if begin is None or not begin.is_number:
                return False
            try:
                bs = env.block_sizes[bid].from_config_int(self.state.config)
            except exc.InvalidConfig:
                return False
            if bs <= 0:
                return False
            self.extents[ti] = bs
            self.begins[ti] = int(begin)
        return True

    def _walk(
        self,
        node: object,
        tiles: set[torch.fx.Node],
        divisions: list[tuple[int, object]],
    ) -> bool:
        """Walk the allowlisted integer expression shape."""
        seen: set[torch.fx.Node] = set()

        def rec(n: object) -> bool:
            if self._const_int(n) is not None:
                return True
            if not isinstance(n, torch.fx.Node):
                return False
            if n in seen:
                return True
            seen.add(n)
            name = self._op_name(n)
            if name == "tile_index":
                tiles.add(n)
                return True
            if name in ("subscript", "load"):
                src = n.args[0]
                if not isinstance(src, torch.fx.Node) or not self._is_op(
                    src, "tile_index"
                ):
                    return False
                tiles.add(src)
                return True
            if name in ("sym_size.int", "_get_symnode", "sym_size"):
                self._unknown_scalars.add(n)
                return True
            if name in self._DIV:
                d = self._const_int(n.args[1])
                if d is None or d <= 0:
                    return False
                divisions.append((d, n.args[0]))
                return rec(n.args[0])
            if name in self._RSHIFT:
                shift = self._const_int(n.args[1])
                if shift is None or shift < 0:
                    return False
                divisions.append((1 << shift, n.args[0]))
                return rec(n.args[0])
            if name in self._BITWISE_AND:
                divisor, dividend = self._bitwise_and_divisor(n)
                if divisor is None:
                    return False
                divisions.append((divisor, dividend))
                return rec(dividend)
            if name in self._MUL:
                # Allowlist affine scaling only.
                if not any(self._const_int(a) is not None for a in n.args):
                    return False
                return all(rec(a) for a in n.args)
            if name in self._ADD:
                return all(rec(a) for a in n.args)
            return False

        return rec(node)

    def _eval(self, node: object) -> object:
        """Evaluate an allowlisted index expression for program 0."""
        c = self._const_int(node)
        if c is not None:
            return c
        assert isinstance(node, torch.fx.Node)
        if node in self._cache:
            return self._cache[node]
        name = self._op_name(node)
        if name == "tile_index":
            v: object = (
                torch.arange(self.extents[node], dtype=torch.int64) + self.begins[node]
            )
        elif node in self._unknown_scalars:
            v = 0
        elif name in ("subscript", "load"):
            base = self._eval(node.args[0])
            assert isinstance(base, torch.Tensor)
            index = node.args[1]
            assert isinstance(index, (tuple, list))
            # Replay broadcast subscripts such as ``tile.index[None, :]``.
            v = base[tuple(index)]  # pyrefly: ignore [bad-index, bad-argument-type]
        else:
            args = [self._eval(a) for a in node.args]
            assert callable(node.target)
            v = node.target(*args, **node.kwargs)
        self._cache[node] = v
        return v

    @staticmethod
    def _max_run(offset: torch.Tensor) -> int:
        """Largest power-of-two k s.t. every tile-aligned group of k along the last
        axis is consecutive (off[..., j*k + t] == off[..., j*k] + t)."""
        n = offset.shape[-1]
        best = 1
        k = 2
        while k <= n and n % k == 0:
            grp = offset.reshape(*offset.shape[:-1], n // k, k)
            expect = grp[..., :1] + torch.arange(k, dtype=offset.dtype)
            if torch.equal(grp, expect):
                best = k
                k *= 2
            else:
                break
        return best

    @staticmethod
    def _op_name(node: object) -> str:
        target = getattr(node, "target", None)
        name = getattr(target, "__name__", None)
        return name or str(target)

    def _has_unknown_scalar(self, node: object) -> bool:
        seen: set[torch.fx.Node] = set()

        def rec(n: object) -> bool:
            if not isinstance(n, torch.fx.Node) or n in seen:
                return False
            seen.add(n)
            return n in self._unknown_scalars or any(rec(arg) for arg in n.args)

        return rec(node)

    @classmethod
    def _bitwise_and_divisor(cls, node: torch.fx.Node) -> tuple[int | None, object]:
        if len(node.args) != 2:
            return None, None
        for i, arg in enumerate(node.args):
            mask = cls._const_int(arg)
            if mask is None or mask <= 0:
                continue
            divisor = mask + 1
            if divisor & (divisor - 1) == 0:
                return divisor, node.args[1 - i]
        return None, None

    @classmethod
    def _is_op(cls, node: object, name: str) -> bool:
        return isinstance(node, torch.fx.Node) and cls._op_name(node) == name

    @staticmethod
    def _const_int(x: object) -> int | None:
        if isinstance(x, bool):
            return None
        if isinstance(x, int):
            return int(x)
        if isinstance(x, torch.SymInt):
            try:
                return int(x)
            except Exception:
                return None
        return None


def index_tensor_laid_along_one_dim(
    index: Sequence[object], region: Sequence[int | torch.SymInt]
) -> bool:
    """Whether the pointer of an access through ``index`` has more dims than
    ``region``, the shape that ``SubscriptIndexing.compute_shape`` types for
    it.

    Where the subscript's index tensors do not all stand together (a tile, a
    slice, a new axis or an integer between them) and one of them has two
    dims or more, ``compute_per_dim_indexing`` lays that index tensor along
    ONE dim of the region (``expand_str``): its further dims are dims of the
    pointer that the region does not have, and they meet the lanes of the
    region's last dims (KNOWN_GAPS.md,
    ``index-tensor-of-several-dims-apart-from-another-index-tensor``)."""
    if CompileEnvironment.current().tensor_indexer_broadcast_group(index) is not None:
        return False
    return any(isinstance(k, torch.Tensor) and 1 < k.ndim < len(region) for k in index)


def operand_without_leading_ones(
    state: CodegenState,
    operand: ast.AST,
    dims: Sequence[int | torch.SymInt],
    region: Sequence[int | torch.SymInt],
    *,
    index: Sequence[object],
    every_dim: bool = False,
) -> ast.AST:
    """``operand``, typed with ``dims``, for the region of a Triton pointer
    with the dims ``region`` (the value of a store or an atomic, an operand
    of ``hl.atomic_cas``, or a ``bool`` mask): with the dims the pointer
    has for it.

    One rule, for an operand of any rank.  Its dims are aligned with the
    region's from the last one, as broadcasting aligns them, and each dim
    of the POINTER that the operand reaches gets one dim of the operand:
    the block of the pointer's dim where the operand runs along it, one
    element where the operand has one element along every dim of the
    region that the pointer's dim holds.  The operand is reshaped to those
    dims, which keeps its elements: the dims that go or merge hold one
    element each.

    Three things differ between an operand's typed dims and the pointer's:

    - Dims ahead of the region's.  An assignment in eager drops the leading
      dims of one element that a value has beyond its target's
      (``out[tile] = x[tile][None, :]``); Triton refuses an operand of more
      dims than its pointer ("Expected pointer argument to have shape
      ...").  They are dropped where each is the literal 1 and the dims
      that stay are the region's: each one element, or the lanes of the
      region's dim it lies along (``_holds_the_lanes_of``: the same tile's
      block, or as many elements of a dim that no tile gives).  That is
      asked of the dims as they are typed, including a selected index
      axis already resized to the pointer's backing. Whatever block the
      config gives a tile, an operand has its reshape at every block size or at
      none.  Triton refuses any other operand with the dims in place, as
      it did.  With them dropped it would broadcast wherever the block
      sizes let it (a tile's block of one element over a whole dim, four
      elements of a range over a block of four), to a result that changes
      with the config.
    - Tiles that ``flatten_loops`` made one dim of the pointer.  An operand
      with one element along each of them (``w[tile_k][None, None, :]`` for
      ``out[tile_m, tile_n, tile_k]``) is a block with a dim of one element
      for each in the code; it gets one such dim for them all.  With a dim
      left over, an operand of the region's rank is refused by its rank,
      and one of fewer dims is aligned one dim off: a dim ahead of the pair
      (``v[tile_j][:, None, None]`` for ``out[tile_i, tile_j, tile_m,
      tile_n]``) lands on the pointer's dim before its own, a shape error
      where the two blocks differ and the wrong elements where they are
      equal.  An operand with the tiles' own dims is one dim in the code
      already, and one with a dim of some of those tiles alone does not
      occur: a tensor of that shape takes the loop's flatten choice away
      (``FlattenedTileStrategy.update_allow_flattened``).
    - Dims of the pointer ahead of the operand's.  Triton's store adds
      them, and its atomics since Triton 3.8; ``tl.broadcast_to``, which
      ``hl.atomic_cas`` needs for its operands, refuses another rank than
      its shape's.  A reshaped operand gets a dim of one element for each;
      one that needs no reshape is returned as it is, and gets them by a
      subscript of ``None`` where ``every_dim`` asks for them.

    The pair's logical dims are no shape of the code (its block is one run
    of the flattened elements), so the rule is stated on the pointer's dims.

    An operand of ONE element (every dim the literal 1) is not reshaped.
    Its type does not say whether the code holds a block or a scalar (a
    load through scalars and new axes is one: ``KNOWN_GAPS.md``,
    ``load-through-scalars-is-rank-0``): Triton splats the scalar, and
    refuses its reshape to ``[1]``.  With ``every_dim`` it gets the dims
    ahead of its own by a subscript, as a block needs them.

    The rule is not asked where the pointer has dims that the region does
    not (``index_tensor_laid_along_one_dim``, ``index`` being the access's
    subscript: an index tensor of two dims or more, but fewer than the
    region's, that stands apart from the subscript's other index tensors):
    the region's dims are then no dims of the pointer, and an operand
    reshaped to them would land on the pointer's last dims, a result that
    changes with the block size.  The operand keeps the dims it is written
    with, Triton's to judge.  A value of a store or an atomic add, or a
    mask, of more dims than the pointer is Triton's rank error, and one of
    the pointer's rank broadcasts over it as written.  ``hl.atomic_cas``
    (``every_dim``) broadcasts its operands to the region's shape: an
    operand of fewer dims than the region gets dims of one element ahead
    of its own up to the region's rank, as it gave them before this rule,
    and one of more dims than the region, the pointer's rank among them,
    is Triton's rank error.
    """

    def one(size: int | torch.SymInt) -> bool:
        return isinstance(size, int) and size == 1

    if index_tensor_laid_along_one_dim(index, region):
        if every_dim and 0 < len(dims) < len(region):
            subscript = ", ".join(
                ["None"] * (len(region) - len(dims)) + [":"] * len(dims)
            )
            return expr_from_string(f"{{value}}[{subscript}]", value=operand)
        return operand

    extra = max(len(dims) - len(region), 0)
    if (
        not dims
        or isinstance(operand, ast.Constant)
        or not all(one(size) for size in dims[:extra])
    ):
        return operand
    trailing = dims[extra:]
    # The region's dim that the operand's first dim is aligned with
    first = len(region) - len(trailing)
    groups = state.tile_strategy.physical_dims(region)
    if (
        (extra or len(groups) < len(region))
        and (env := CompileEnvironment.current()).logical_widths
        and env.has_padded_factories
        and env.codegen_name == "triton"
        and (node := state.fx_node) is not None
        and isinstance(subscript := node.args[1], (tuple, list))
    ):
        # broadcast_singleton_tail has already aligned these operands
        # to the pointer's backing. Drop a leading one from [1, 4] as
        # [4] even if the original value was typed [1, 2].
        rank, positions = index_axes(subscript, node)
        if rank == len(region):
            trailing = list(trailing)
            for axis in selected_index_axes(subscript, positions):
                if axis < first:
                    continue
                size = _resolve_configured_extent(trailing[axis - first], state.config)
                if (
                    size is not None
                    and size > 1
                    and _resolve_configured_extent(region[axis], state.config)
                    is not None
                ):
                    trailing[axis - first] = region[axis]
    if extra and not all(
        one(size) or _holds_the_lanes_of(size, region[first + position])
        for position, size in enumerate(trailing)
    ):
        return operand
    ahead = sum(1 for group in groups if group[-1] < first)

    def with_dims_ahead(value: ast.AST) -> ast.AST:
        if not every_dim or first == 0:
            return value
        subscript = ", ".join(["None"] * ahead + [":"] * (len(groups) - ahead))
        return expr_from_string(f"{{value}}[{subscript}]", value=value)

    if all(one(size) for size in trailing):
        return with_dims_ahead(operand)
    target: list[int | torch.SymInt] = []
    reshaped = extra > 0
    for group in groups[ahead:]:
        sizes = [trailing[position - first] for position in group if position >= first]
        if len(sizes) > 1 and all(one(size) for size in sizes):
            target.append(1)
            reshaped = True
        else:
            target.extend(sizes)
    if not reshaped:
        return with_dims_ahead(operand)
    # One dim for each dim of the pointer, those ahead of the operand's
    # too: Triton 3.7's atomics take no value of fewer dims than their
    # pointer.
    shape = state.tile_strategy.shape_str([1] * ahead + target)
    backend = CompileEnvironment.current().backend
    return expr_from_string(backend.reshape_expr("{value}", shape), value=operand)


def mask_without_leading_ones(
    state: CodegenState,
    extra_mask: ast.AST | None,
    mask: object,
    tensor: object,
    subscript: Sequence[object],
) -> ast.AST | None:
    """``extra_mask`` of a Triton load or store through ``subscript`` of
    ``tensor`` (a tensor, or a stack tensor's pair), with ``mask`` its traced
    value: a ``bool`` mask without the dims of one element it has ahead of
    the region's (``operand_without_leading_ones``)."""
    if (
        extra_mask is None
        or not isinstance(mask, torch.Tensor)
        or mask.dtype != torch.bool
    ):
        return extra_mask
    if isinstance(tensor, tuple) and isinstance(tensor[0], torch.Tensor):
        tensor = tensor[0]
    if not isinstance(tensor, torch.Tensor):
        return extra_mask
    region = SubscriptIndexing.compute_shape(tensor, [*subscript], state)
    return operand_without_leading_ones(
        state, extra_mask, tuple(mask.shape), region, index=subscript
    )


def _typed_dims_of_the_value(state: CodegenState) -> tuple[int | torch.SymInt, ...]:
    """The dims that the value of the store or atomic being lowered was
    typed with; none for a number."""
    if state.fx_node is not None and len(state.fx_node.args) > 2:
        value_node = state.fx_node.args[2]
        if isinstance(value_node, torch.fx.Node):
            typed = value_node.meta.get("val")
            if isinstance(typed, torch.Tensor):
                return tuple(typed.shape)
    return ()


class PointerIndexingStrategy(IndexingStrategy):
    """Generate the original pointer math to load/store from tensors"""

    def __init__(self, *, wide_offsets: bool = False) -> None:
        self.wide_offsets = wide_offsets

    def codegen_load(
        self,
        state: CodegenState,
        fake_tensor: torch.Tensor,
        subscript: list[object],
        extra_mask: ast.AST | None,
        eviction_policy: ast.AST | None,
        cache_modifier: ast.AST | None,
        *,
        output_order: Sequence[int] | None = None,
    ) -> ast.AST:
        """``output_order`` loads ``permute(tensor[subscript], output_order)``
        directly: the offsets and mask are laid out in that order
        (``SubscriptIndexing.compute_per_dim_indexing``).  It is only for a
        subscript whose offset stays block shaped and broadcasts nothing
        (``triton.memory_ops._dot_operand_load_order`` checks that)."""
        squeeze = _unit_tile_dims(state, fake_tensor, subscript, extra_mask)
        indexing = SubscriptIndexing.create(
            state,
            fake_tensor,
            subscript,
            extra_mask,
            wide_offsets=self.wide_offsets,
            squeeze=squeeze,
            output_order=output_order,
        )
        assert not squeeze or (
            indexing.block_shaped_offset and not indexing.needs_broadcast()
        )
        assert output_order is None or (
            indexing.block_shaped_offset and not indexing.needs_broadcast()
        )
        extra = ""
        if indexing.has_mask():
            # For FP8 dtypes, use other=0.0 (float literal) instead of other=0 (int literal)
            # because Triton cannot cast integer 0 to FP8 types
            if fake_tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                extra = ", other=0.0"
            else:
                extra = ", other=0"
        name = state.device_function.tensor_arg(fake_tensor).name
        offset_ast = indexing.index_expr
        if indexing.has_mask() and not indexing.block_shaped_offset:
            # The size-1 dimensions dropped every block shaped term from the
            # offset, and Triton cannot mask a scalar pointer. Add a block shaped
            # zero to restore the shape without changing the offset.
            env = CompileEnvironment.current()
            shape_str = state.tile_strategy.shape_str(
                SubscriptIndexing.compute_shape(fake_tensor, subscript, state)
            )
            offset_ast = expr_from_string(
                f"{{offset}} + {env.backend.zeros_expr(shape_str, env.index_type())}",
                offset=offset_ast,
            )
        # Optional hint for the allowlisted blocked-gather pattern (a tensor
        # index, which keeps every dim).
        try:
            contiguity = _PointerLoadContiguity(state, fake_tensor, subscript).derive()
        except Exception:
            contiguity = None
        if contiguity is not None and not squeeze:
            # Triton propagates the hint from ``index``, but not ``index * 1``.
            inner_ast = offset_ast
            if (
                isinstance(inner_ast, ast.BinOp)
                and isinstance(inner_ast.op, ast.Mult)
                and isinstance(inner_ast.right, ast.Constant)
                and inner_ast.right.value == 1
            ):
                inner_ast = inner_ast.left
            offset_ast = expr_from_string(
                f"tl.max_contiguous({{off}}, {contiguity!r})", off=inner_ast
            )
        extra += ", eviction_policy={ev}" if eviction_policy is not None else ""
        extra += ", cache_modifier={cm}" if cache_modifier is not None else ""
        load_placeholders: dict[str, ast.AST] = {
            "offset": offset_ast,
            "mask": indexing.mask_expr,
        }
        if eviction_policy is not None:
            load_placeholders["ev"] = eviction_policy
        if cache_modifier is not None:
            load_placeholders["cm"] = cache_modifier
        load_expr = expr_from_string(
            f"tl.load({name} + {{offset}}, {{mask}}{extra})",
            **load_placeholders,
        )
        if squeeze:
            # Put back the dropped size-1 dims.
            shape_str = state.tile_strategy.shape_str(
                SubscriptIndexing.compute_shape(fake_tensor, subscript, state)
            )
            load_expr = expr_from_string(
                CompileEnvironment.current().backend.reshape_expr(
                    "{load_expr}", shape_str
                ),
                load_expr=load_expr,
            )
        # If any dimensions need broadcasting from size-1 to block_size, apply broadcast_to
        if indexing.needs_broadcast():
            output_size = SubscriptIndexing.compute_shape(fake_tensor, subscript, state)
            shape_str = state.tile_strategy.shape_str(output_size)
            backend = CompileEnvironment.current().backend
            broadcast = backend.broadcast_to_expr("{load_expr}", shape_str)
            load_expr = expr_from_string(broadcast, load_expr=load_expr)
            if indexing.broadcast_mask_expr is not None:
                # Loads are masked to 0 (``get_masked_value(load)``), which a
                # reduction over the tile relies on, so zero the broadcast
                # lanes past the tile's extent too.
                zero = backend.full_expr([], "0", fake_tensor.dtype)
                load_expr = expr_from_string(
                    backend.where_expr("{mask}", "{load_expr}", zero),
                    mask=indexing.broadcast_mask_expr,
                    load_expr=load_expr,
                )

        return load_expr

    def codegen_store(
        self,
        state: CodegenState,
        fake_tensor: torch.Tensor,
        subscript: list[object],
        value: ast.AST,
        extra_mask: ast.AST | None,
        cache_modifier: ast.AST | None,
        *,
        flatten: bool = False,
    ) -> ast.AST:
        """``flatten`` stores a multi-dimensional tile as one 1-D tensor (the
        same values to the same addresses), for a value the store gives in its
        own shape (``Config.flatten_dot_stores``)."""
        output_size = SubscriptIndexing.compute_shape(fake_tensor, subscript, state)
        flat_dims = self._flat_dims(state, output_size) if flatten else None
        if flat_dims is not None and extra_mask is not None:
            # tl.store broadcasts a mask of lower rank by prepending dims; the
            # flat store expands its mask to the tile, which takes equal ranks,
            # so prepend them here.
            mask_rank = self._extra_mask_rank(state)
            missing = 0 if mask_rank is None else len(flat_dims) - mask_rank
            if mask_rank is None or missing < 0:
                # The plain store takes a constexpr mask and broadcasts a
                # tensor mask whatever its rank.
                flat_dims = None
            elif missing > 0 and mask_rank > 0:
                index = ", ".join(["None"] * missing + [":"] * mask_rank)
                extra_mask = expr_from_string(f"{{mask}}[{index}]", mask=extra_mask)
        indexing = SubscriptIndexing.create(
            state,
            fake_tensor,
            subscript,
            extra_mask,
            for_store=True,
            wide_offsets=self.wide_offsets,
        )
        name = state.device_function.tensor_arg(fake_tensor).name
        if flat_dims is not None and indexing.block_shaped_offset:
            return self._flat_store(
                state, indexing, name, output_size, flat_dims, value, cache_modifier
            )

        # Check if the pointer is effectively scalar but the value has dimensions.
        # This happens when all block-indexed dimensions have size 1 in the target tensor.
        # In this case, we need to reshape the value to scalar to match the pointer.
        backend = CompileEnvironment.current().backend
        needs_squeeze = bool(output_size)
        if (
            not needs_squeeze
            and state.fx_node is not None
            and len(state.fx_node.args) > 2
        ):
            value_node = state.fx_node.args[2]
            if isinstance(value_node, torch.fx.Node):
                val_meta = value_node.meta.get("val")
                needs_squeeze = isinstance(val_meta, torch.Tensor) and val_meta.ndim > 0
        # A pointer broadcast to a wider tile keeps the value's shape instead.
        if (
            not indexing.block_shaped_offset
            and not indexing.needs_broadcast()
            and not isinstance(value, ast.Constant)
            and needs_squeeze
        ):
            value = expr_from_string(backend.reshape_expr("{value}", "[]"), value=value)
        elif indexing.block_shaped_offset or indexing.needs_broadcast():
            value = operand_without_leading_ones(
                state,
                value,
                _typed_dims_of_the_value(state),
                output_size,
                index=subscript,
            )

        extra = ", cache_modifier={cm}" if cache_modifier is not None else ""
        store_placeholders: dict[str, ast.AST] = {
            "value": value,
            "offset": indexing.broadcast_offset(state, output_size),
            "mask": indexing.mask_expr,
        }
        if cache_modifier is not None:
            store_placeholders["cm"] = cache_modifier
        return expr_from_string(
            f"tl.store({name} + {{offset}}, {{value}}, {{mask}}{extra})",
            **store_placeholders,
        )

    @staticmethod
    def _flat_dims(
        state: CodegenState, output_size: list[int | torch.SymInt]
    ) -> list[str] | None:
        """The tile's dims for a flat store, or None where the tile has fewer
        than two dimensions (or shares one between flattened dims) or the
        stored value is not a tile of the store's shape (a broadcast value,
        which ``tl.store`` would expand to the pointer's shape)."""
        env = CompileEnvironment.current()
        value_node = (
            state.fx_node.args[2]
            if state.fx_node is not None and len(state.fx_node.args) > 2
            else None
        )
        value_fake = (
            value_node.meta.get("val")
            if isinstance(value_node, torch.fx.Node)
            else None
        )
        if (
            len(output_size) < 2
            or not isinstance(value_fake, torch.Tensor)
            or value_fake.ndim != len(output_size)
            or not all(map(env.known_equal, value_fake.shape, output_size))
        ):
            return None
        dims = state.tile_strategy.shape_dims(output_size)
        # A flattened tile's dims share one physical dimension.
        return dims if len(dims) == len(output_size) else None

    @staticmethod
    def _flat_store(
        state: CodegenState,
        indexing: SubscriptIndexing,
        name: str,
        output_size: list[int | torch.SymInt],
        dims: list[str],
        value: ast.AST,
        cache_modifier: ast.AST | None,
    ) -> ast.AST:
        """The store as one 1-D ``tl.store`` of the tile's elements in
        row-major order (``dims`` from ``_flat_dims``)."""
        env = CompileEnvironment.current()
        backend = env.backend
        shape_str = f"[{', '.join(dims)}]"
        flat_shape = f"[{' * '.join(dims)}]"
        offset = indexing.broadcast_offset(state, output_size)
        placeholders: dict[str, ast.AST] = {"value": value, "offset": offset}
        mask = "None"
        if indexing.has_mask():
            # A tile mask covers the dims it guards ([BLOCK, 1]); expand it
            # to the tile before flattening.
            mask = backend.reshape_expr(
                backend.broadcast_to_expr("{mask}", shape_str), flat_shape
            )
            placeholders["mask"] = indexing.mask_expr
        extra = ", cache_modifier={cm}" if cache_modifier is not None else ""
        if cache_modifier is not None:
            placeholders["cm"] = cache_modifier
        pointer = backend.reshape_expr(f"{name} + {{offset}}", flat_shape)
        flat_value = backend.reshape_expr("{value}", flat_shape)
        return expr_from_string(
            f"tl.store({pointer}, {flat_value}, {mask}{extra})", **placeholders
        )

    @staticmethod
    def _extra_mask_rank(state: CodegenState) -> int | None:
        """Physical rank of the store's ``extra_mask``, where a flattened
        tile's dims are one (0 for a 0-d tensor), or None for a mask that is
        not a tensor (a Boolean ``hl.register_tunable`` is a ``tl.constexpr``,
        which ``tl.store`` takes and ``tl.broadcast_to`` does not) and for a
        mask with a dim that no tile indexes, whose rank as emitted its shape
        does not give (the load of a one-element slice, of shape [1], is a
        scalar)."""
        node = state.fx_node
        mask = node.args[3] if node is not None and len(node.args) > 3 else None
        fake = mask.meta.get("val") if isinstance(mask, torch.fx.Node) else None
        if not isinstance(fake, torch.Tensor):
            return None
        env = CompileEnvironment.current()
        if any(env.resolve_block_id(size) is None for size in fake.shape):
            return None
        return len(state.tile_strategy.physical_dims([*fake.shape]))

    def codegen_atomic(
        self,
        op: str,
        state: CodegenState,
        fake_tensor: torch.Tensor,
        subscript: list[object],
        value: ast.AST,
        sem: ast.AST,
        extra_mask: ast.AST | None = None,
    ) -> ast.AST:
        indexing = SubscriptIndexing.create(
            state,
            fake_tensor,
            subscript,
            extra_mask,
            for_store=True,
            wide_offsets=self.wide_offsets,
        )
        name = state.device_function.tensor_arg(fake_tensor).name
        output_size = SubscriptIndexing.compute_shape(fake_tensor, subscript, state)
        if indexing.block_shaped_offset or indexing.needs_broadcast():
            value = operand_without_leading_ones(
                state,
                value,
                _typed_dims_of_the_value(state),
                output_size,
                index=subscript,
            )
        # AMD LLVM cannot select BUFFER_ATOMIC_SWAP on f64 (gfx942/gfx950).
        # Convert to the target dtype as tl.atomic_xchg would, then exchange
        # the bits with the native 64-bit integer swap.
        exchange_bits = (
            op == "atomic_xchg" and fake_tensor.dtype == torch.float64 and is_hip()
        )
        if exchange_bits:
            name = f"{name}.to(tl.pointer_type(tl.int64))"
            value = expr_from_string(
                "tl.cast({value}, tl.float64).to(tl.int64, bitcast=True)", value=value
            )
        atomic = expr_from_string(
            f"tl.{op}({name} + {{offset}}, {{value}}, mask={{mask}}, sem={{sem}})",
            offset=indexing.broadcast_offset(state, output_size),
            value=value,
            mask=indexing.mask_expr,
            sem=sem,
        )
        if exchange_bits:
            return expr_from_string(
                "{atomic}.to(tl.float64, bitcast=True)", atomic=atomic
            )
        return atomic


class BlockPtrIndexingStrategy(IndexingStrategy):
    """Use block_ptr to load/store from tensors"""

    def codegen_load(
        self,
        state: CodegenState,
        fake_tensor: torch.Tensor,
        subscript: list[object],
        extra_mask: ast.AST | None,
        eviction_policy: ast.AST | None,
        cache_modifier: ast.AST | None,
    ) -> ast.AST:
        # Triton's python-only block-pointer rewrite (triton-lang/triton#9668,
        # in the triton 3.8 series) lowers a block-pointer load with
        # padding_option='zero' to a masked load whose `other` is the integer
        # literal 0, which Triton cannot cast to FP8 (triton-lang/triton#10751).
        # Fall back to pointer indexing, which uses other=0.0 for FP8. Gated on the
        # affected Triton version so the fallback drops once upstream is fixed.
        fp8_block_ptr_unsupported = (
            fake_tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            and fp8_block_ptr_padding_broken()
        )
        if (
            not BlockedSubscriptIndexing.is_supported(state, fake_tensor, subscript)
            or fp8_block_ptr_unsupported
        ):
            log.debug(
                "block_ptr indexing requested but unsupported for this load (%s); "
                "falling back to pointer indexing",
                "FP8 block-pointer padding broken on this Triton version"
                if fp8_block_ptr_unsupported
                else "unsupported access pattern",
            )
            return PointerIndexingStrategy().codegen_load(
                state,
                fake_tensor,
                subscript,
                extra_mask,
                eviction_policy,
                cache_modifier,
            )
        indexing = BlockedSubscriptIndexing.create(
            state,
            fake_tensor,
            subscript,
            prove_origins=block_ptr_offsets_must_fit_int32(),
        )
        if indexing.needs_pointer():
            return PointerIndexingStrategy().codegen_load(
                state,
                fake_tensor,
                subscript,
                extra_mask,
                eviction_policy,
                cache_modifier,
            )
        if not indexing.narrows_wide_offsets():
            # Keep the tensor's bounds, which the block pointer's boundary
            # check gave, as the descriptor path's fallback does.
            lanes = indexing.descriptor_lane_mask(state)
            return PointerIndexingStrategy(wide_offsets=True).codegen_load(
                state,
                fake_tensor,
                subscript,
                lanes
                if extra_mask is None
                else expr_from_string(
                    "{lanes} & {extra}", lanes=lanes, extra=extra_mask
                ),
                eviction_policy,
                cache_modifier,
            )
        extra = ""
        extra += ", eviction_policy={ev}" if eviction_policy is not None else ""
        extra += ", cache_modifier={cm}" if cache_modifier is not None else ""
        load_placeholders: dict[str, ast.AST] = {
            "block_ptr": indexing.make_block_ptr(state)
        }
        if eviction_policy is not None:
            load_placeholders["ev"] = eviction_policy
        if cache_modifier is not None:
            load_placeholders["cm"] = cache_modifier
        result = indexing.reshape_load(
            state,
            expr_from_string(
                f"tl.load({{block_ptr}}, boundary_check={indexing.boundary_check(state)}, padding_option='zero'{extra})",
                **load_placeholders,
            ),
        )

        if extra_mask is not None:
            result = expr_from_string(
                "tl.where({extra_mask}, {value}, 0)",
                extra_mask=extra_mask,
                value=result,
            )

        return result

    def codegen_store(
        self,
        state: CodegenState,
        fake_tensor: torch.Tensor,
        subscript: list[object],
        value: ast.AST,
        extra_mask: ast.AST | None,
        cache_modifier: ast.AST | None,
    ) -> ast.AST:
        if extra_mask is not None or not BlockedSubscriptIndexing.is_supported(
            state, fake_tensor, subscript, for_store=True
        ):
            return PointerIndexingStrategy().codegen_store(
                state, fake_tensor, subscript, value, extra_mask, cache_modifier
            )
        indexing = BlockedSubscriptIndexing.create(
            state,
            fake_tensor,
            subscript,
            for_store=True,
            prove_origins=block_ptr_offsets_must_fit_int32(),
        )
        if indexing.needs_pointer():
            return PointerIndexingStrategy().codegen_store(
                state, fake_tensor, subscript, value, extra_mask, cache_modifier
            )
        if not indexing.narrows_wide_offsets():
            # Keep the tensor's bounds, as codegen_load does (extra_mask is
            # None here).
            return PointerIndexingStrategy(wide_offsets=True).codegen_store(
                state,
                fake_tensor,
                subscript,
                value,
                indexing.descriptor_lane_mask(state),
                cache_modifier,
            )
        store_value = indexing.reshape_store(state, value)
        store_value = cast_ast(store_value, fake_tensor.dtype)
        extra = ", cache_modifier={cm}" if cache_modifier is not None else ""
        placeholders: dict[str, ast.AST] = {
            "block_ptr": indexing.make_block_ptr(state),
            "value": store_value,
        }
        if cache_modifier is not None:
            placeholders["cm"] = cache_modifier
        return expr_from_string(
            f"tl.store({{block_ptr}}, {{value}}, boundary_check={indexing.boundary_check(state)}{extra})",
            **placeholders,
        )


class _RowGather(NamedTuple):
    """A tensor-descriptor load of the rows a 1-D index names, each over one
    contiguous column box (``_row_gather``)."""

    rows: ast.AST  # the row index, 1-D
    count: int
    columns: BlockedSubscriptIndexing  # the gathered dim one coordinate: [1, C]


class _BoundedRowGather(NamedTuple):
    """The load of a ``_RowGather`` whose column index can wrap inside of the box: by
    pointers, under a mask of what is in the tensor (a TMA gather reads zeros outside)."""

    inside: ast.AST


def _row_gather(
    state: CodegenState, fake_tensor: torch.Tensor, subscript: list[object]
) -> _RowGather | _BoundedRowGather | str | None:
    """The TMA gather (``Backend.tma_row_gathers``) a load is: ``t[rows,
    columns]`` or ``t[rows[:, None], columns[None, :]]``, an integer ``rows``
    on the outer dim of a row-major 2-D tensor and columns a tensor descriptor
    would read; else why not, or None if no index gathers.  A ``_BoundedRowGather``
    is a load that the caller has to do by pointers.  The hardware
    (``cp.async.bulk.tensor.2d...tile::gather4``) moves 4 rows a message (at
    least 8: Triton's rule) of at most 32-bit elements, a column box of at
    least 32 bytes starting 16-byte aligned, zeros past the tensor's end (as a
    descriptor load's box: ``BlockedSubscriptIndexing.is_supported``); a masked
    row (a partial tile of indices) would read the row its index names, not 0."""
    env = CompileEnvironment.current()
    config = state.device_function.config
    if not any(
        isinstance(k, torch.Tensor)
        and k.ndim > 0
        and _contiguous_integer_tensor_index_at(state, k, i) is None
        for i, k in enumerate(subscript)
    ):
        return None
    if not env.backend.tma_row_gathers:
        return f"the {env.backend.name} backend has no TMA gather"
    rows, columns = subscript if len(subscript) == 2 else (None, None)
    signature = env.tensor_descriptor_layout_signature(fake_tensor)
    if (
        fake_tensor.ndim != 2
        or signature is None
        or signature[0] != 1
        or not isinstance(rows, torch.Tensor)
        or rows.dtype not in (torch.int32, torch.int64)
    ):
        return "it is no t[rows, columns] of a row-major 2-D tensor"
    if fake_tensor.element_size() > 4:
        return "TMA moves elements of at most 32 bits"
    if rows.ndim == 2 and env.known_equal(rows.size(1), 1):
        # ``t[rows[:, None], columns[None, :]]``: columns' unit dim drops out.
        if not (
            isinstance(columns, torch.Tensor)
            and columns.ndim == 2
            and env.known_equal(columns.size(0), 1)
        ):
            return "a [rows, 1] index takes a [1, columns] index"
        columns = columns[0]
    elif rows.ndim != 1:
        return "the row index is not 1-D"
    count = _resolve_configured_extent(rows.size(0), config)
    if count is None or count < 8:
        return "the gather takes a static count of at least 8 rows"
    if any(
        (block_id := env.get_block_id(size)) is not None
        and state.codegen.mask_var(_resolve_codegen_block_id(state, block_id))
        for size in rows.shape
    ):
        return "the row index is a partial tile: a masked row would not read 0"
    gathered = [0, columns]
    if not TensorDescriptorIndexingStrategy.is_supported(state, fake_tensor, gathered):
        return "the column box takes no tensor descriptor"
    if masks_contiguous_index_lanes(state, fake_tensor, gathered, for_store=False):
        return "the column index has masked lanes: a masked column would not read 0"
    boxed = BlockedSubscriptIndexing.create(
        state, fake_tensor, gathered, for_descriptor=True
    )
    width = _resolve_configured_extent(boxed.block_shape[1], config)
    if width is None or width * fake_tensor.element_size() < 32:
        return "the column box is under 32 bytes"
    # The whole-box rule's contiguous origin (``whole_box_descriptor``).
    if 1 not in boxed.aligned_descriptor_axes and not _origin_multiple(
        state, columns, 1, width, 16 // fake_tensor.element_size()
    ):
        return "the column box's start is not provably 16-byte aligned"
    result = cast("torch.Tensor", state.fx_node.meta["val"])  # pyrefly: ignore [missing-attribute]
    if [_resolve_configured_extent(d, config) for d in result.shape] != [count, width]:
        # (So a slice's box is the slice: no padded lanes.)
        return "the result is not [rows, columns]"
    index = _subscript_index_ast(state, 0)
    assert index is not None
    if rows.ndim == 2:
        index = expr_from_string(f"tl.reshape({{x}}, [{count}])", x=index)
    if boxed.lanes_ahead_of_wrap:
        size = state.device_function.tensor_size(fake_tensor, 0).name
        inside = expr_from_string(
            f"(({{rows}} >= 0) & ({{rows}} < {size}))[:, None] & {{columns}}[None, :]",
            rows=state.codegen.lift(index, dce=True, prefix="rows"),
            columns=boxed.descriptor_lane_mask(state),
        )
        return _BoundedRowGather(inside)
    if rows.dtype == torch.int64:
        # (``is_supported`` proved the extents fit int32.)
        index = expr_from_string("tl.cast({x}, tl.int32)", x=index)
    return _RowGather(index, count, boxed)


def _block_shaped_value(
    state: CodegenState,
    indexing: BlockedSubscriptIndexing,
    fake_tensor: torch.Tensor,
    subscript: list[object],
    value: ast.AST,
) -> ast.AST:
    """``value`` of the store or atomic being lowered as a block of its
    subscript's shape. A descriptor takes a value of its box's shape, where
    Triton's pointer store and atomics broadcast one themselves: a number, a
    scalar, a value of fewer dims (aligned at the last one) or with a dim of
    size 1; and Helion's pointer path drops the dims of one element that a
    value has ahead of the subscript's (``operand_without_leading_ones``,
    whose rule gives the value its dims here too, as for the operands of
    ``hl.atomic_cas``)."""
    if state.fx_node is None or len(state.proxy_args) <= 2:
        return value
    stored = state.proxy_args[2]
    shape = indexing.reshaped_size
    env = CompileEnvironment.current()
    if isinstance(stored, torch.Tensor):
        dims = tuple(stored.shape)
        if len(dims) == len(shape) and not any(
            env.known_equal(have, 1) and not env.known_equal(want, 1)
            for have, want in zip(dims, shape, strict=True)
        ):
            return value
        if all(env.known_equal(size, 1) for size in dims):
            # One element (also a 0-d value), which Triton's code may hold
            # as a scalar or as a block: the scalar of either.
            value = expr_from_string(
                env.backend.reshape_expr("{value}", "[]"), value=value
            )
        else:
            value = operand_without_leading_ones(
                state, value, dims, shape, index=subscript, every_dim=True
            )
    elif isinstance(stored, (int, float, torch.SymInt, torch.SymFloat, torch.SymBool)):
        # The cast makes a tensor of a number, which has no shape to broadcast.
        value = cast_ast(value, fake_tensor.dtype)
    else:
        return value
    return expr_from_string(
        env.backend.broadcast_to_expr("{value}", state.tile_strategy.shape_str(shape)),
        value=value,
    )


def _stored_in_another_dtype(state: CodegenState, fake_tensor: torch.Tensor) -> bool:
    """Whether the value of the store or atomic being lowered is a tensor of
    another dtype than ``fake_tensor``'s."""
    if state.fx_node is None or len(state.proxy_args) <= 2:
        return False
    stored = state.proxy_args[2]
    return isinstance(stored, torch.Tensor) and stored.dtype != fake_tensor.dtype


class TensorDescriptorIndexingStrategy(IndexingStrategy):
    """Use TensorDescriptor to load/store from tensors"""

    @staticmethod
    def _extra_mask_dimension_bounds(
        state: CodegenState,
        fake_tensor: torch.Tensor,
        subscript: list[object],
        *,
        for_store: bool = False,
    ) -> dict[int, ast.AST] | None:
        """Represent ``extra_mask`` via descriptor dimension bounds if it is a
        conjunction of ``index < bound`` checks on contiguous tensor-indexed axes.

        Args:
            state: Codegen state providing ``fx_node`` (index nodes and
                ``extra_mask``) and active variable resolution scope.
            fake_tensor: Target FakeTensor whose dimensions and stride-1 layout
                are checked against the mask bounds.
            subscript: Parsed subscript elements for the load or store.
            for_store: Whether lowering a store (``extra_mask`` at ``args[3]``)
                rather than a load (``extra_mask`` at ``args[2]``).

        Returns:
            ``{}`` if all bounds match the tensor's static sizes; a non-empty
            ``{tensor_dim: bound_ast}`` mapping for dimensions requiring a
            device-side dynamic upper bound; or ``None`` if ``extra_mask``
            cannot be folded into descriptor bounds and requires fallback
            masking or pointer indexing.

        Example::

            # For out of shape [total_M, N] (stride [N, 1]):
            #   row_idx = base_row + hl.arange(BM)
            #   col_idx = base_col + hl.arange(BN)
            #   mask = (row_idx < group_end)[:, None] & (col_idx < N)[None, :]
            #   hl.store(out, [row_idx, col_idx], val, extra_mask=mask)
            #
            # Returns {0: <AST for group_end>} (dim 1 matches N statically),
            # eliminating the software mask / tl.where by folding both bounds
            # into the descriptor shape (``DeviceFunction.tensor_descriptor_arg``):
            #   desc_raw_bound = tl.minimum(tl.cast(group_end, tl.int64), total_M)
            #   desc_bound = tl.cast(tl.maximum(desc_raw_bound, 1), tl.int32)
            #   out_desc = tl.make_tensor_descriptor(
            #       out, [desc_bound, N], [stride_0, 1], [BM, BN]
            #   )
            #   out_desc.store([base_row, base_col], val)
            # A descriptor dimension is at least 1, so a bound of zero or less
            # is clamped to 1 and ``descriptor_box_live`` keeps the box dead
            # through its ``desc_raw_bound > 0`` term.
        """
        from ..language import view_ops

        fx_node = state.fx_node
        assert fx_node is not None
        index_nodes = fx_node.args[1]
        assert isinstance(index_nodes, (list, tuple))
        mask_node = fx_node.args[3 if for_store else 2]

        output_rank, axes_by_position = index_axes(subscript, fx_node)

        dims_by_index_and_axis: dict[
            tuple[object, int], tuple[int, int | torch.SymInt]
        ] = {}
        tensor_dim = 0
        for pos, k in enumerate(subscript):
            if k is None:
                continue
            if (
                isinstance(k, torch.Tensor)
                and (dims := axes_by_position.get(pos)) is not None
                and len(dims) == 1
                and (axis := dims[0]) is not None
                and _contiguous_integer_tensor_index_at(state, k, pos) is not None
            ):
                dims_by_index_and_axis[
                    (_unwrap_subgraph_placeholder(index_nodes[pos]), axis)
                ] = (tensor_dim, fake_tensor.size(tensor_dim))
            tensor_dim += 1

        if not dims_by_index_and_axis:
            return None

        env = CompileEnvironment.current()
        layout_sig = env.tensor_descriptor_layout_signature(fake_tensor)
        assert layout_sig is not None
        stride_one_dim = layout_sig[0]
        host_td = env.backend.host_tensor_descriptors(state.device_function.config)

        dynamic_bounds: dict[int, ast.AST] = {}
        seen_dims: set[int] = set()

        def check_mask(node: object, outer_axes: tuple[int, ...]) -> bool:
            node = _unwrap_subgraph_placeholder(node)
            if not isinstance(node, torch.fx.Node):
                return False
            val = node.meta.get("val")
            if (
                not isinstance(val, torch.Tensor)
                or val.ndim == 0
                or val.ndim > len(outer_axes)
            ):
                return False
            axes = outer_axes[len(outer_axes) - val.ndim :]
            if node.target is view_ops.subscript:
                sub_spec = node.args[1]
                assert isinstance(sub_spec, (list, tuple))
                if not all(s is None or s == slice(None) for s in sub_spec):
                    return False
                inner_axes = tuple(
                    ax for ax, s in zip(axes, sub_spec, strict=True) if s == slice(None)
                )
                return check_mask(node.args[0], inner_axes)
            if node.target is torch.ops.aten.bitwise_and.Tensor:
                return check_mask(node.args[0], axes) and check_mask(node.args[1], axes)
            if len(axes) != 1 or node.target not in (
                torch.ops.aten.lt.Scalar,
                torch.ops.aten.lt.Tensor,
            ):
                return False
            lhs = _unwrap_subgraph_placeholder(node.args[0])
            match = dims_by_index_and_axis.get((lhs, axes[0]))
            if match is None:
                return False
            t_dim, dim_size = match
            if t_dim in seen_dims:
                return False
            rhs = _unwrap_subgraph_placeholder(node.args[1])
            if node.target is torch.ops.aten.lt.Scalar:
                rhs_val = rhs.meta.get("val") if isinstance(rhs, torch.fx.Node) else rhs
                if isinstance(rhs_val, (int, torch.SymInt)) and env.known_equal(
                    rhs_val, dim_size
                ):
                    seen_dims.add(t_dim)
                    return True
                return False
            # Only fold dynamic bounds on non-stride-one dims: shrinking the
            # contiguous dimension's descriptor shape to an arbitrary runtime
            # bound (including 1 for non-positive bounds) can violate contiguous
            # width alignment contracts (e.g., 4-byte width alignment on 2D
            # block I/O) and invalidate contiguous-axis alignment assumptions.
            if (
                not host_td
                and t_dim != stride_one_dim
                and isinstance(rhs, torch.fx.Node)
                and isinstance(rhs_val := rhs.meta.get("val"), torch.Tensor)
                and rhs_val.ndim == 0
                and rhs_val.dtype in (torch.int32, torch.int64)
                and (resolved := _resolve_node_ast(state, rhs)) is not None
            ):
                index_fake = (
                    lhs.meta.get("val") if isinstance(lhs, torch.fx.Node) else None
                )
                if isinstance(index_fake, torch.Tensor) and _integer_scalar_wider_than(
                    rhs, index_fake.dtype
                ):
                    # PyTorch compares in the index vector's dtype, to which
                    # it narrows the bound.
                    resolved = cast_ast(resolved, index_fake.dtype)
                seen_dims.add(t_dim)
                dynamic_bounds[t_dim] = resolved
                return True
            return False

        return (
            dynamic_bounds if check_mask(mask_node, tuple(range(output_rank))) else None
        )

    @staticmethod
    def is_supported(
        state: CodegenState,
        fake_tensor: torch.Tensor,
        subscript: list[object],
        *,
        for_store: bool = False,
        unswizzled: bool = False,
    ) -> bool:
        """Check if tensor descriptor indexing is supported with additional
        requirements.  ``unswizzled``: a load into an unswizzled shared tile (a
        Gluon ring's block scales for ``tcgen05.cp``), whose rows form no
        swizzle atom."""
        # First check the basic BlockedSubscriptIndexing requirements
        if not BlockedSubscriptIndexing.is_supported(
            state,
            fake_tensor,
            subscript,
            allow_descriptor_coordinates=True,
            for_store=for_store,
        ):
            return False

        # Additional tensor descriptor requirements:
        # 1) ndim must be between 2 and 5, every extent positive (a dynamic
        # extent's class keys its emptiness)
        env = CompileEnvironment.current()
        if not (2 <= fake_tensor.ndim <= 5) or any(
            env.size_hint(size) == 0 for size in fake_tensor.size()
        ):
            return False
        # A bool tensor keeps pointer indexing: no descriptor takes ``*i1``.
        if not tensor_descriptor_supports_dtype(fake_tensor.dtype):
            return False

        # 2) Exactly one dimension must be contiguous. Triton may permute the
        # descriptor so this dimension is last, but support checks are easier
        # to express in the original tensor dimension order.
        config = DeviceFunction.current().config
        element_size = fake_tensor.element_size()
        layout_signature = env.tensor_descriptor_layout_signature(fake_tensor)
        if layout_signature is None:
            return False
        stride_one_dim, stride_aligned_dims = layout_signature
        if stride_one_dim is None:
            # There should be exactly one dimension with stride==1
            return False
        for dim, is_aligned in enumerate(stride_aligned_dims):
            if dim != stride_one_dim and not is_aligned:
                return False

        if not env.tensor_descriptor_base_is_aligned(fake_tensor):
            env.note_descriptor_refusal(fake_tensor)
            return False
        has_layout_guard = env.has_tensor_descriptor_layout_guard(fake_tensor)

        def is_dynamic(size: int | torch.SymInt) -> bool:
            if isinstance(size, int):
                return False
            expression = _symint_expr(size)
            if expression is None:
                return True
            expression = env.specialize_expr(env.shape_env.replace(expression))
            return bool(expression.free_symbols)

        if any(map(is_dynamic, fake_tensor.size())) and not has_layout_guard:
            # A source-less dynamic allocation has no replayable extent
            # classifier. Keep its descriptor access on pointer indexing.
            return False

        exceed = env.backend.tiles_exceed_extents

        def valid_block_size(block_size: int | torch.SymInt | None, idx: int) -> bool:
            """``idx``: the tensor dimension."""
            if (
                not isinstance(block_size, int)
                or block_size <= 0
                or (
                    env.device.type == "cuda"
                    and block_size > CUDA_TENSOR_DESCRIPTOR_MAX_BLOCK_SIZE
                    # A contiguous dim wider than the 128-byte swizzle is
                    # issued as several boxes of at most 256.
                    and not (
                        exceed
                        and idx == stride_one_dim
                        and block_size * element_size % 128 == 0
                        and block_size * element_size <= 1024
                    )
                )
                or block_size & (block_size - 1) != 0
            ):
                return False

            if (
                get_tensor_descriptor_fn_name()
                == "tl._experimental_make_tensor_descriptor"
            ):
                # https://github.com/triton-lang/triton/blob/d654e0f2d91f07496454e0fcbec2a9b97df37d47/python/triton/language/semantic.py#L1162
                threshold = 32 // fake_tensor.dtype.itemsize
                if idx == 0:
                    threshold = min(8, threshold)

                if fake_tensor.ndim == 2 and block_size < threshold:
                    return False

            # CUDA TMA descriptors require boxDim <= tensorDim in every
            # dimension (see PR #2555) unless the backend's tiles exceed
            # extents. For a statically-known size we compare directly; for a
            # symbolic/dynamic dimension (e.g. an unspecialized matmul M) we
            # compare against the size hint, which is the dimension's extent
            # while the autotuner benchmarks. Matmul block-size overshoot can
            # raise a block above a small dynamic dim, which would otherwise
            # build an invalid descriptor and crash with a misaligned-address
            # error.
            if not exceed and block_size > env.size_hint(fake_tensor.size(idx)):
                return False

            # Tensor-descriptor path (TMA + WGMMA / stmatrix writes)
            # moves data in 16-byte chunks. Enforce a 16-byte minimum so the
            # generated stores stay aligned and avoid misaligned-address errors.
            # Leading batch dims sit outside the 2D smem tile and need only fit:
            # the tile is the descriptor's last two dims (the contiguous one
            # moved last).
            order = [d for d in range(fake_tensor.ndim) if d != stride_one_dim]
            batch = idx in order[: fake_tensor.ndim - 2]
            # TMA itself constrains only the contiguous box dimension; a load's
            # other tile dimension needs only a swizzle atom of rows (none
            # unswizzled).
            outer_load = (
                exceed
                and not for_store
                and idx != stride_one_dim
                and (unswizzled or block_size >= 8)
            )
            return batch or outer_load or block_size * element_size >= 16

        # 4) Validate subscript forms and collect the descriptor block_shape in
        # tensor-dimension order. Scalar indices become block_shape=1, which is
        # fine for batch/head dimensions but invalid if it lands on the
        # contiguous dimension checked below.
        descriptor_block_shape: list[int | torch.SymInt] = []
        sizes = fake_tensor.size()
        strides = fake_tensor.stride()
        if (
            env.index_dtype == torch.int64
            and not env.backend.host_tensor_descriptors(config)
            and (
                env.settings.index_dtype is not None
                or not env.backend.uses_triton_compiler
            )
        ):
            # Keep pointers for an explicit int64 request and where the
            # layout guard does not key extents (td_layout_extractor).
            # Otherwise a binding for (2**20, 2048) can reuse a descriptor
            # with tl.cast(offset_0, tl.int32) for (2**31, 64).
            return False
        # Both host and device descriptors take signed Int32 tile coordinates.
        # Direct inputs key this width class in their descriptor layout guard.
        if not all(
            _tensor_dimension_fits_int32(size)
            or (
                env.dispatch_guards_enforced
                and has_layout_guard
                and env.size_hint(size) < 2**31
            )
            for size in sizes
        ):
            return False
        size_stride = collections.deque(zip(sizes, strides, strict=True))
        for i, k in enumerate(subscript):
            if k is None:
                continue
            size, stride = size_stride.popleft()
            if isinstance(k, int):
                # Python integer indexing collapses this tensor dimension to a
                # scalar offset, so the descriptor block in that dimension is 1.
                descriptor_block_shape.append(1)
            elif isinstance(k, slice):
                # Slices with steps are not supported in tensor descriptor mode
                if k.step is not None and k.step != 1:
                    return False
                slice_size = compute_slice_size(k, size)
                block_size = env.allocate_reduction_dimension(slice_size).from_config(
                    config
                )
                if not valid_block_size(block_size, len(descriptor_block_shape)):
                    return False
                assert isinstance(block_size, int)
                descriptor_block_shape.append(block_size)
            elif (
                tile_info := _get_tile_with_offset_info(k, state.fx_node, i)
            ) is not None:
                # Tensor marked as tile.index + offset
                block_size = (
                    tile_info.block_size
                    if tile_info.block_size is not None
                    else env.block_sizes[tile_info.block_id].from_config(config)
                )
                if not valid_block_size(block_size, len(descriptor_block_shape)):
                    return False
                assert isinstance(block_size, int)
                descriptor_block_shape.append(block_size)
            elif isinstance(k, torch.SymInt):
                if (origin := _block_size_origin(k)) is not None:
                    block_size = env.block_sizes[origin.block_id].from_config(config)
                    if not valid_block_size(block_size, len(descriptor_block_shape)):
                        return False
                    assert isinstance(block_size, int)
                    descriptor_block_shape.append(block_size)
                else:
                    # Lowerable scalar SymInt offsets also collapse the tensor
                    # dimension to block_shape=1. The final stride-one check
                    # below decides whether that scalar dimension is legal for
                    # tensor descriptors.
                    descriptor_block_shape.append(1)
                    if not _scalar_symint_can_codegen_as_scalar(k):
                        return False
            elif isinstance(k, torch.Tensor):
                if _is_scalar_integer_tensor_index(k):
                    if not CompileEnvironment.current().backend.host_tensor_descriptors(
                        config
                    ):
                        # Device-produced scalar descriptor coordinates are part
                        # of the host-descriptor feature.
                        return False
                    descriptor_block_shape.append(1)
                    continue
                info = _contiguous_integer_tensor_index_at(state, k, i)
                if info is None:
                    return False
                block_size = _resolve_configured_extent(info.extent, config)
                if not valid_block_size(block_size, len(descriptor_block_shape)):
                    return False
                assert block_size is not None
                descriptor_block_shape.append(block_size)

        if len(descriptor_block_shape) != fake_tensor.ndim:
            return False
        # Triton requires the descriptor's contiguous dimension to cover at
        # least 16 bytes. This catches cases like g[batch, tile_t, head], where
        # scalar head indexing would emit block_shape=[1, block_t, 1] and the
        # stride-one dimension would move only one element.
        return valid_block_size(descriptor_block_shape[stride_one_dim], stride_one_dim)

    def codegen_load(
        self,
        state: CodegenState,
        fake_tensor: torch.Tensor,
        subscript: list[object],
        extra_mask: ast.AST | None,
        eviction_policy: ast.AST | None,
        cache_modifier: ast.AST | None,
    ) -> ast.AST:
        if not self.is_supported(state, fake_tensor, subscript):
            gather = _row_gather(state, fake_tensor, subscript)
            if isinstance(gather, _RowGather):
                return self._codegen_gather(
                    state, fake_tensor, gather, extra_mask, eviction_policy
                )
            pointer = PointerIndexingStrategy()
            if isinstance(gather, _BoundedRowGather):
                pointer = PointerIndexingStrategy(wide_offsets=True)
                extra_mask = (
                    gather.inside
                    if extra_mask is None
                    else expr_from_string(
                        "({inside}) & ({mask})", inside=gather.inside, mask=extra_mask
                    )
                )
                gather = "the column index can wrap inside of its box"
            if gather is not None:
                log.info(
                    "%s: a pointer gather, no TMA gather: %s",
                    getattr(state.fx_node, "name", "a load"),
                    gather,
                )
            return pointer.codegen_load(
                state,
                fake_tensor,
                subscript,
                extra_mask,
                eviction_policy,
                cache_modifier,
            )
        indexing = BlockedSubscriptIndexing.create(
            state, fake_tensor, subscript, for_descriptor=True
        )
        if indexing.broadcasts_tile and not indexing.pad_overshoot():
            # The box holds a broadcast tile dim as 1 (see ``needs_pointer``).
            return PointerIndexingStrategy().codegen_load(
                state,
                fake_tensor,
                subscript,
                extra_mask,
                eviction_policy,
                cache_modifier,
            )
        if masks_contiguous_index_lanes(
            state, fake_tensor, subscript, for_store=False
        ) or (
            _in_warp_specialized_loop(state)
            and not whole_box_origins_aligned(state, indexing, subscript)
        ):
            # A box would take lanes that the pointer path masks. And guarded
            # descriptor loads emit nested scf.if branches mixing TMA and
            # pointer fallback loads, which breaks Triton's sm100
            # PartitionLoops pass in warp-specialized loops. Either way the
            # access is the guarded load's pointer arm, which keeps the
            # descriptor's bounds beside the pointer path's own masks: a
            # lane outside the tensor reads zero.
            return PointerIndexingStrategy(wide_offsets=True).codegen_load(
                state,
                fake_tensor,
                subscript,
                indexing.bounded_lane_mask(state, extra_mask),
                eviction_policy,
                cache_modifier,
            )
        dynamic_bounds = (
            self._extra_mask_dimension_bounds(
                state, fake_tensor, subscript, for_store=False
            )
            if extra_mask is not None
            else {}
        )
        desc_arg = indexing.tensor_descriptor_arg(state, dynamic_bounds=dynamic_bounds)

        # A whole-box origin needs no guard: a dead box reads zeros from TMA.
        guarded = not whole_box_descriptor(
            state, indexing, subscript, desc_arg.dynamic_bound_vars
        )
        # Load from tensor descriptor with permuted offsets
        backend = CompileEnvironment.current().backend
        state.device_function.record_tma_load(desc_arg.name, eviction_policy)
        load_expr = expr_from_string(
            backend.descriptor_call(
                "load",
                desc_arg.name,
                indexing.offsets_str_permuted(state, desc_arg),
            )
        )

        # Apply inverse permutation to the loaded result if needed
        if desc_arg.permutation is not None:
            load_expr = expr_from_string(
                f"tl.permute({{load_result}}, {desc_arg.inverse_permutation!r})",
                load_result=load_expr,
            )

        result = indexing.reshape_load(state, load_expr)
        if guarded and (native := indexing.native_descriptor_box(state)):
            # A folded mask is applied by the descriptor's shape, so the
            # pointer arm applies it itself; one that is not folded is
            # applied to either arm's result below.
            fallback = PointerIndexingStrategy(wide_offsets=True).codegen_load(
                state,
                fake_tensor,
                subscript,
                indexing.bounded_lane_mask(
                    state, extra_mask if dynamic_bounds is not None else None
                ),
                eviction_policy,
                cache_modifier,
            )
            result = expr_from_string(
                f"{{box}} if {native} else {{fallback}}", box=result, fallback=fallback
            )
        if guarded and (
            live := indexing.descriptor_box_live(state, desc_arg.dynamic_bound_vars)
        ):
            shape = state.tile_strategy.shape_str(indexing.reshaped_size)
            zero = backend.zeros_expr(shape, backend.dtype_str(fake_tensor.dtype))
            result = expr_from_string(f"{{box}} if {live} else {zero}", box=result)

        if extra_mask is not None and dynamic_bounds is None:
            result = expr_from_string(
                "tl.where({extra_mask}, {value}, 0)",
                extra_mask=extra_mask,
                value=result,
            )

        return result

    @staticmethod
    def _codegen_gather(
        state: CodegenState,
        fake_tensor: torch.Tensor,
        gather: _RowGather,
        extra_mask: ast.AST | None,
        eviction_policy: ast.AST | None = None,
    ) -> ast.AST:
        """``gather``'s rows by one TMA gather, on a descriptor of one row's
        column box laid out for ``gather.count`` of them."""
        box = gather.columns
        desc = state.device_function.tensor_descriptor_arg(
            fake_tensor, box.block_shape, gather_rows=gather.count
        ).name
        state.device_function.record_tma_load(desc, eviction_policy)
        result = expr_from_string(
            CompileEnvironment.current().backend.descriptor_call(
                "gather", desc, f"{{rows}}, tl.cast({box.offsets[1]}, tl.int32)"
            ),
            rows=gather.rows,
        )
        if extra_mask is not None:
            result = expr_from_string(
                "tl.where({extra_mask}, {value}, 0)",
                extra_mask=extra_mask,
                value=result,
            )
        return result

    def codegen_store(
        self,
        state: CodegenState,
        fake_tensor: torch.Tensor,
        subscript: list[object],
        value: ast.AST,
        extra_mask: ast.AST | None,
        cache_modifier: ast.AST | None,
    ) -> ast.AST:
        if not self.is_supported(state, fake_tensor, subscript, for_store=True):
            return PointerIndexingStrategy().codegen_store(
                state, fake_tensor, subscript, value, extra_mask, cache_modifier
            )
        dynamic_bounds = (
            self._extra_mask_dimension_bounds(
                state, fake_tensor, subscript, for_store=True
            )
            if extra_mask is not None
            else {}
        )
        if dynamic_bounds is None:
            return PointerIndexingStrategy().codegen_store(
                state, fake_tensor, subscript, value, extra_mask, cache_modifier
            )
        indexing = BlockedSubscriptIndexing.create(
            state, fake_tensor, subscript, for_store=True, for_descriptor=True
        )
        if indexing.broadcasts_tile and not indexing.pad_overshoot():
            return PointerIndexingStrategy().codegen_store(
                state, fake_tensor, subscript, value, extra_mask, cache_modifier
            )
        warp_specialized = _in_warp_specialized_loop(state)
        restores_itself = state.fx_node is not None and bool(
            state.fx_node.meta.get(RESTORES_ITSELF_META)
        )
        if (
            restores_itself
            and warp_specialized
            and state.device_function.uses_async_proxy_global
        ):
            # Its copy from an earlier iteration may still be in flight, and
            # no drain reaches a warp-specialized worker's bulk group
            # (``DeviceFunction._check_async_store_drain``). A plain store is
            # ordered after the earlier copy, from the same thread.
            return PointerIndexingStrategy().codegen_store(
                state, fake_tensor, subscript, value, extra_mask, cache_modifier
            )
        if masks_contiguous_index_lanes(
            state, fake_tensor, subscript, for_store=True
        ) or (
            warp_specialized
            and not whole_box_origins_aligned(state, indexing, subscript)
        ):
            # As for a load: the pointer arm of the guarded store, which
            # drops the lanes outside the tensor as the descriptor does.
            return PointerIndexingStrategy(wide_offsets=True).codegen_store(
                state,
                fake_tensor,
                subscript,
                value,
                indexing.bounded_lane_mask(state, extra_mask),
                cache_modifier,
            )
        state.device_function.note_tma_store(warp_specialized=warp_specialized)
        if restores_itself:
            # Its copy from an earlier iteration may still be in flight.
            for statement in state.device_function.async_store_drain():
                state.add_statement(statement)

        desc_arg = indexing.tensor_descriptor_arg(state, dynamic_bounds=dynamic_bounds)
        # A whole-box origin needs no guard: TMA drops a dead box's writes.
        guarded = not whole_box_descriptor(
            state, indexing, subscript, desc_arg.dynamic_bound_vars
        )
        # Apply permutation to the value being stored if needed
        store_value = indexing.reshape_store(
            state, _block_shaped_value(state, indexing, fake_tensor, subscript, value)
        )
        store_value = cast_ast(store_value, fake_tensor.dtype)

        if desc_arg.permutation is not None:
            # Apply permutation to the value
            store_value = expr_from_string(
                f"tl.permute({{store_val}}, {desc_arg.permutation!r})",
                store_val=store_value,
            )

        backend = CompileEnvironment.current().backend
        store = expr_from_string(
            backend.descriptor_call(
                "store",
                desc_arg.name,
                f"{indexing.offsets_str_permuted(state, desc_arg)}, {{value}}",
            ),
            value=store_value,
        )
        if not guarded:
            return store

        def fallback_store() -> ast.AST:
            return PointerIndexingStrategy(wide_offsets=True).codegen_store(
                state,
                fake_tensor,
                subscript,
                value,
                indexing.bounded_lane_mask(state, extra_mask),
                cache_modifier,
            )

        return indexing.guarded_descriptor_store(
            state,
            store,
            fallback_store,
            desc_arg.dynamic_bound_vars,
        )

    # The ops TMA's cp.reduce.async.bulk.tensor has through Triton's
    # descriptor API, each with the dtypes Triton takes for it
    # (``TritonSemantic.descriptor_atomic_*``, which asserts on any other);
    # its pointer atomics take the rest.
    _TMA_ATOMIC_INTEGERS: ClassVar[frozenset[torch.dtype]] = frozenset(
        {torch.uint32, torch.int32, torch.uint64, torch.int64}
    )
    _TMA_ATOMIC_HALVES: ClassVar[frozenset[torch.dtype]] = frozenset(
        {torch.float16, torch.bfloat16}
    )
    _TMA_ATOMIC_DTYPES: ClassVar[dict[str, frozenset[torch.dtype]]] = {
        "atomic_add": (_TMA_ATOMIC_INTEGERS - {torch.int64})
        | _TMA_ATOMIC_HALVES
        | {torch.float32},
        "atomic_and": _TMA_ATOMIC_INTEGERS,
        "atomic_max": _TMA_ATOMIC_INTEGERS | _TMA_ATOMIC_HALVES,
        "atomic_min": _TMA_ATOMIC_INTEGERS | _TMA_ATOMIC_HALVES,
        "atomic_or": _TMA_ATOMIC_INTEGERS,
        "atomic_xor": _TMA_ATOMIC_INTEGERS,
    }

    def codegen_atomic(
        self,
        op: str,
        state: CodegenState,
        fake_tensor: torch.Tensor,
        subscript: list[object],
        value: ast.AST,
        sem: ast.AST,
        extra_mask: ast.AST | None = None,
    ) -> ast.AST:
        fallback = PointerIndexingStrategy().codegen_atomic
        # A TMA reduction takes no per-lane mask; TileIR doesn't support
        # tt.descriptor_reduce yet
        if (
            extra_mask is not None
            or CompileEnvironment.current().backend_name == "tileir"
        ):
            return fallback(op, state, fake_tensor, subscript, value, sem, extra_mask)
        # Only certain ops are supported by TMA reduce, each for some dtypes
        if fake_tensor.dtype not in self._TMA_ATOMIC_DTYPES.get(op, ()):
            return fallback(op, state, fake_tensor, subscript, value, sem)
        # Descriptor atomics return void; fall back if the return value is used
        if state.fx_node is not None and len(state.fx_node.users) > 0:
            return fallback(op, state, fake_tensor, subscript, value, sem)
        # Descriptor atomics have no sem parameter; fall back for non-relaxed
        if isinstance(sem, ast.Constant) and sem.value != "relaxed":
            return fallback(op, state, fake_tensor, subscript, value, sem)
        if not self.is_supported(state, fake_tensor, subscript, for_store=True):
            return fallback(op, state, fake_tensor, subscript, value, sem)
        indexing = BlockedSubscriptIndexing.create(
            state, fake_tensor, subscript, for_store=True, for_descriptor=True
        )
        if indexing.broadcasts_tile and not indexing.pad_overshoot():
            return fallback(op, state, fake_tensor, subscript, value, sem)
        warp_specialized = _in_warp_specialized_loop(state)
        half_extrema = op in ("atomic_min", "atomic_max") and fake_tensor.dtype in (
            torch.float16,
            torch.bfloat16,
        )

        def bounded_pointer_atomic() -> ast.AST:
            return PointerIndexingStrategy(wide_offsets=True).codegen_atomic(
                op,
                state,
                fake_tensor,
                subscript,
                value,
                sem,
                indexing.descriptor_lane_mask(state),
            )

        masked = masks_contiguous_index_lanes(
            state, fake_tensor, subscript, for_store=True
        )
        if masked and half_extrema:
            # A box would take the masked lanes, and Triton's pointer
            # atomics have no half-precision minimum or maximum.
            raise exc.BackendUnsupported(
                CompileEnvironment.current().backend.name,
                f"{op} on {fake_tensor.dtype} through an index vector with "
                "lanes that a partial tile or a padded range masks: Triton "
                "has a half-precision atomic minimum or maximum through a "
                "tensor descriptor only, whose box takes every lane",
            )
        if masked or (
            warp_specialized
            and not half_extrema
            and not whole_box_origins_aligned(state, indexing, subscript)
        ):
            # As for a store: the pointer arm of the guarded atomic.
            return bounded_pointer_atomic()
        state.device_function.note_tma_store(warp_specialized=warp_specialized)
        # A whole-box origin needs no guard, as for a store.
        guarded = not whole_box_descriptor(state, indexing, subscript)
        desc_arg = indexing.tensor_descriptor_arg(state)
        atomic_value = indexing.reshape_store(
            state, _block_shaped_value(state, indexing, fake_tensor, subscript, value)
        )
        if _stored_in_another_dtype(state, fake_tensor):
            # Triton's pointer atomics convert the value to the tensor's
            # dtype. Its descriptor atomics take the value as it is.
            atomic_value = cast_ast(atomic_value, fake_tensor.dtype)

        if desc_arg.permutation is not None:
            atomic_value = expr_from_string(
                f"tl.permute({{value}}, {desc_arg.permutation!r})",
                value=atomic_value,
            )

        atomic = expr_from_string(
            f"{indexing.tensor_descriptor(state)}.{op}({indexing.offsets_str_permuted(state)}, {{value}})",
            value=atomic_value,
        )

        def misaligned() -> ast.AST:
            if half_extrema:
                # Native TMA has half-precision extrema, Triton's pointer
                # atomics do not. Only a live box ineligible for TMA fails.
                message = (
                    f"{op} on {fake_tensor.dtype} requires a 16-byte-aligned descriptor "
                    "address and nonnegative coordinates without a gap"
                )
                return expr_from_string(
                    CompileEnvironment.current().backend.device_error_stmt(message)
                )
            return bounded_pointer_atomic()

        if not guarded:
            return atomic
        return indexing.guarded_descriptor_store(state, atomic, misaligned)


class StackIndexingStrategy:
    """
    Generate pointer math for stacking load/store to several device memory pointers sharing the same indexing.

    offset, mask are calculated for the tensor_like template tensor and then broadcasted to each dev_ptr
    , with the results stacked.

    e.g. for a 1D offset tensor and a 1D dev_ptr array, the stack offset is:
    stack_offset = dev_ptrs[:, None] + offset[None, :]

    """

    @staticmethod
    def get_broadcast_str(
        stack_shape: ShapeLike,
        subscript_shape: ShapeLike,
    ) -> tuple[str, str]:
        """
        Args:
            stack_shape: shape of the dev_ptr tensor.
            subscript_shape: shape of subscription for each individual tensor.

        Returns:
            the broadcast str for dev_ptrs and individual tensor offset.
        """
        stack_broadcast_keys = [":" for _ in stack_shape] + [
            "None" for _ in subscript_shape
        ]
        stack_broadcast = f"[{', '.join(stack_broadcast_keys)}]"
        tensor_broadcast_keys = ["None" for _ in stack_shape] + [
            ":" for _ in subscript_shape
        ]
        tensor_broadcast = f"[{', '.join(tensor_broadcast_keys)}]"

        return stack_broadcast, tensor_broadcast

    @staticmethod
    def get_element_broadcast_slice(dim_index: int, total_dims: int) -> str:
        broadcast_keys = ["None"] * total_dims
        broadcast_keys[dim_index] = ":"
        return f"[{', '.join(broadcast_keys)}]"

    @staticmethod
    def get_mask_expr(
        state: CodegenState,
        indexing: SubscriptIndexing,
        stack_shape: ShapeLike,
        subscript_shape: ShapeLike,
    ) -> ast.AST | None:
        stack_broadcast, tensor_broadcast = StackIndexingStrategy.get_broadcast_str(
            stack_shape, subscript_shape
        )

        mask_exprs = []
        dev_ptr_mask_exprs = []
        # Generate Mask

        for dim, size in enumerate(stack_shape):
            if (
                index := CompileEnvironment.current().get_block_id(size)
            ) is not None and (mask_var := state.codegen.mask_var(index)) is not None:
                expand = state.tile_strategy.expand_str(stack_shape, dim)
                dev_ptr_mask_exprs.append(f"({mask_var}{expand})")

        if dev_ptr_mask_exprs:
            dev_ptr_mask_expr = f"({'&'.join(dev_ptr_mask_exprs)})"
            if len(dev_ptr_mask_exprs) < len(stack_shape):
                dev_ptr_mask_expr = f"tl.broadcast_to({dev_ptr_mask_expr}, {state.tile_strategy.shape_str(stack_shape)})"
            dev_ptr_mask_expr = f"({dev_ptr_mask_expr}){stack_broadcast}"
            mask_exprs.append(dev_ptr_mask_expr)

        if indexing.has_mask():
            mask_exprs.append(f"({{tensor_mask}}){tensor_broadcast}")
            return expr_from_string(
                "&".join(mask_exprs), tensor_mask=indexing.mask_expr
            )
        if mask_exprs:
            return expr_from_string("&".join(mask_exprs))
        return None

    @staticmethod
    def codegen_load(
        state: CodegenState,
        stack_tensor: tuple[torch.Tensor, torch.Tensor],
        dev_ptrs_ast: ast.AST,
        subscript: list[object],
        extra_mask: ast.AST | None,
        eviction_policy: ast.AST | None,
        cache_modifier: ast.AST | None,
    ) -> ast.AST:
        tensor_like, dev_ptrs = stack_tensor
        indexing = SubscriptIndexing.create(state, tensor_like, subscript, extra_mask)
        if (broadcast_mask := indexing.broadcast_mask_expr) is not None:
            # Load broadcast dims through a broadcast pointer, masked by their
            # tiles, so the lanes past a tile's extent are 0 like any load's.
            if indexing.has_mask():
                broadcast_mask = expr_from_string(
                    "{mask} & {broadcast_mask}",
                    mask=indexing.mask_expr,
                    broadcast_mask=broadcast_mask,
                )
            indexing = indexing._replace(mask_expr=broadcast_mask)
        subscripts_shape = SubscriptIndexing.compute_shape(
            tensor_like, subscript, state
        )
        stack_shape = [*dev_ptrs.size()]

        mask_expr = StackIndexingStrategy.get_mask_expr(
            state, indexing, stack_shape, subscripts_shape
        )
        extra = ", other=0"
        if mask_expr is None:
            mask_expr = expr_from_string("None")
            extra = ""

        stack_broadcast, tensor_broadcast = StackIndexingStrategy.get_broadcast_str(
            stack_shape, subscripts_shape
        )

        dtype = triton_type(tensor_like.dtype)
        extra += ", eviction_policy={ev}" if eviction_policy is not None else ""
        extra += ", cache_modifier={cm}" if cache_modifier is not None else ""
        load_placeholders: dict[str, ast.AST] = {
            "base": dev_ptrs_ast,
            "offset": indexing.broadcast_offset(state, subscripts_shape),
            "mask": mask_expr,
        }
        if eviction_policy is not None:
            load_placeholders["ev"] = eviction_policy
        if cache_modifier is not None:
            load_placeholders["cm"] = cache_modifier
        return expr_from_string(
            f"tl.load(({{base}}.to(tl.pointer_type({dtype}))){stack_broadcast} + ({{offset}}){tensor_broadcast}, {{mask}}{extra})",
            **load_placeholders,
        )

    @staticmethod
    def codegen_store(
        state: CodegenState,
        stack_tensor: tuple[torch.Tensor, torch.Tensor],
        dev_ptrs_ast: ast.AST,
        subscript: list[object],
        value: ast.AST,
        extra_mask: ast.AST | None,
        cache_modifier: ast.AST | None,
    ) -> ast.AST:
        tensor_like, dev_ptrs = stack_tensor
        indexing = SubscriptIndexing.create(
            state, tensor_like, subscript, extra_mask, for_store=True
        )
        subscripts_shape = SubscriptIndexing.compute_shape(
            tensor_like, subscript, state
        )
        stack_shape = [*dev_ptrs.size()]

        mask_expr = StackIndexingStrategy.get_mask_expr(
            state, indexing, stack_shape, subscripts_shape
        )
        if mask_expr is None:
            mask_expr = expr_from_string("None")

        stack_broadcast, tensor_broadcast = StackIndexingStrategy.get_broadcast_str(
            stack_shape, subscripts_shape
        )

        dtype = triton_type(tensor_like.dtype)
        extra = ", cache_modifier={cm}" if cache_modifier is not None else ""
        placeholders: dict[str, ast.AST] = {
            "base": dev_ptrs_ast,
            "value": value,
            "offset": indexing.broadcast_offset(state, subscripts_shape),
            "mask": mask_expr,
        }
        if cache_modifier is not None:
            placeholders["cm"] = cache_modifier
        return expr_from_string(
            f"tl.store({{base}}.to(tl.pointer_type({dtype})){stack_broadcast} + ({{offset}}){tensor_broadcast}, {{value}}, {{mask}}{extra})",
            **placeholders,
        )


class _PermutedExpansion:
    """``TileStrategyDispatch``'s index expansion for an access laid out as
    ``permute(result, order)``.

    An index or mask that broadcasts onto result dim ``i`` lands on the dim
    that ``i`` moves to, ``order.index(i)``, of the permuted shape: the
    offsets then address the same elements as the result's in the permuted
    order.  Only ``expand_str`` is permuted; the multi-dim expansions of
    tensor indices and jagged tile masks are not supported.
    """

    def __init__(
        self,
        tile_strategy: TileStrategyDispatch,
        output_size: list[int | torch.SymInt],
        order: Sequence[int],
    ) -> None:
        assert sorted(order) == list(range(len(output_size))), order
        self._tile_strategy = tile_strategy
        self._output_size = output_size
        self.permuted_size = [output_size[dim] for dim in order]
        self.position = {dim: position for position, dim in enumerate(order)}

    def expand_str(self, shape: ShapeLike, i: int) -> str:
        assert shape is self._output_size
        return self._tile_strategy.expand_str(self.permuted_size, self.position[i])

    def expand_dims_str(self, shape: ShapeLike, start_idx: int, num_dims: int) -> str:
        raise AssertionError("a permuted access has no tensor indices")

    def jagged_tile_expand_str(
        self, src_shape: ShapeLike, dst_shape: ShapeLike, position: int
    ) -> str:
        raise AssertionError("a permuted access has no jagged tiles")

    def supports_index_rank_expansion(self) -> bool:
        return self._tile_strategy.supports_index_rank_expansion()


@dataclasses.dataclass
class PerDimIndexing:
    """Per-dimension index expressions and mask from walking a subscript."""

    dim_index_exprs: tuple[str, ...]
    mask_expr: ast.AST
    broadcast_dims: tuple[tuple[int, int | torch.SymInt], ...]
    output_size: list[int | torch.SymInt]
    # Per tensor dimension, whether that dimension's index is block shaped (a
    # tile/tensor index rather than a scalar). Parallel to dim_index_exprs.
    block_dims: tuple[bool, ...] = ()
    # A load's masks of the tiles it broadcasts size-1 dims onto
    broadcast_mask_expr: ast.AST | None = None

    def has_mask(self) -> bool:
        return not (
            isinstance(self.mask_expr, ast.Constant) and self.mask_expr.value is None
        )

    def needs_broadcast(self) -> bool:
        return len(self.broadcast_dims) > 0


SUBSCRIPT_LOAD_META = "subscript_load"
"""Set on the load of ``src[index]``. A bare tile in a subscript is a
slice, whereas ``hl.load(src, [tile])`` uses the tile's coordinates."""


SUBSCRIPT_ASSIGNMENT_META = "subscript_assignment"
"""Set in the meta of a store that the device IR made from a subscript
assignment (``dst[index] = value``): type propagation compared that value's
rank with the region the subscript was typed with.  A call of ``hl.store``
makes the same kind of node without it."""


REPLACED_TILE_INDEX_META = "replaced_tile_index"
"""In the meta of a load or store: the index tensors ``tile.index`` that
``device_ir.remove_unnecessary_tile_index`` replaced by their tile, by their
position in the subscript.  Eager mode broadcasts such an index tensor with
those beside it, and a tile with none."""


def _refuse_value_typed_for_a_paired_region(
    state: CodegenState,
    index: list[object],
    region: Sequence[int | torch.SymInt],
    *,
    for_store: bool,
) -> None:
    """Refuse a load or an assignment through a 0-d index tensor whose value
    type propagation admitted for another region than this lowering
    addresses.

    Type propagation sees ``tile.index`` as an index tensor, and a 0-d index
    tensor beside it and another index tensor of one dim (a second tile's
    index, one gathered through a tile, a range, a host tensor) makes it
    broadcast the set together: one dim for all of them (KNOWN_GAPS.md,
    zero-dim-index-counts-among-index-tensors).  In a load or a store a tile
    index is then replaced by its tile
    (``device_ir.remove_unnecessary_tile_index``), which is no index tensor:
    what is left of the set broadcasts in another way or not at all, and the
    lowering addresses a region of more dims than the value was typed for.
    A tensor assigned there (``out[row, r[tile_r], tile_c.index] =
    y[tile_r]``) was compared with the paired region, and is broadcast into
    the larger one from the right: what lands where can change with the
    block sizes, and the same assignment with an int for the 0-d index
    tensor is a ``RankMismatch``.

    So the test is that comparison's trace: an assignment
    (``SUBSCRIPT_ASSIGNMENT_META``, which the device IR marks) of a tensor
    with fewer dims than the region, which ``propagate_setitem`` admits only
    for a region typed with as few; or a load whose traced value has fewer
    dims than the region, which the same shape function gave it for the
    subscript it was traced with.

    Let through: a number, which is stored to the region as beside an int;
    and a call of ``hl.store``, whose value nothing compared with a region
    (it is broadcast into the region as beside an int).  Only a lowering
    that expands index expressions is held to this (Triton): a strategy
    with one index per thread is left as it is.  One tile in blocks of one
    element, where the larger region is the pair itself
    (``_one_tile_pairs_with_itself``).  And a copy through one subscript
    (``_copies_through_one_subscript``) whose region holds each tile's
    block at one dim: its load and its store address the same region, and
    nothing is broadcast.

    The error names the way to a dim each: with the tile written in the
    place of its own index (``out[x, z, tile] = src[x, z, tile] * 2.0``)
    type propagation types the tile's dim, the region the lowering
    addresses, in the load and in the store.
    """
    from ..language import memory_ops

    node = state.fx_node
    if (
        node is None
        or not state.tile_strategy.supports_index_rank_expansion()
        or not any(isinstance(k, torch.Tensor) and k.ndim == 0 for k in index)
    ):
        return
    if node.target is memory_ops.load and not for_store:
        typed = node.meta.get("val")
    elif (
        node.target is memory_ops.store
        and for_store
        and node.meta.get(SUBSCRIPT_ASSIGNMENT_META)
    ):
        value = node.args[2]
        typed = value.meta.get("val") if isinstance(value, torch.fx.Node) else value
    else:
        return
    if isinstance(typed, torch.Tensor) and 0 < typed.ndim < len(region):
        if _one_tile_pairs_with_itself(
            state, index, region, typed if for_store else None
        ):
            return
        # A copy is the same at every block size where each tile's block
        # stands at one dim of the region.  One tile's block at two dims (its
        # own index beside an index tensor gathered through it) meets itself
        # block by block, in a copy as in any other access.
        tiles = [
            tile.block_id
            for size in region
            if (tile := _tile_of_the_block(size)) is not None
        ]
        if len(set(tiles)) == len(tiles) and _copies_through_one_subscript(
            node, for_store=for_store
        ):
            return
        env = CompileEnvironment.current()
        raise exc.BackendUnsupported(
            env.backend_name,
            "a load or an assignment of a tensor through a 0-d index tensor "
            "that was typed together with a tile's index: whether the index "
            "tensors then pair up or index a dim each is not decided, and the "
            f"value has {typed.ndim} dim(s) where the region has {len(region)}; "
            "for a dim each, write the tile in the place of its own index "
            "(`out[x, z, tile]` for `out[x, z, tile.index]`)",
        )


def _copies_through_one_subscript(node: torch.fx.Node, *, for_store: bool) -> bool:
    """Whether the load or the assignment being lowered is one half of a copy
    through one subscript: ``dst[S] = f(src[S])`` with ``f`` pointwise ops
    whose other operands are numbers, and ``S`` the same entries on both
    sides (``out[x, z, tile.index] = src[x, z, tile.index] * 2.0``).

    The lowering addresses one region for both halves, whatever region the
    value was typed with: the loaded value has the dims of that region in
    the code, and the store takes each of its elements to the place it was
    loaded from.  Nothing is broadcast, at any block size.  A loaded value
    with any other use (a reduction, an operand of another shape, a store
    through another subscript) is no such copy, and neither is an assigned
    value that was not loaded through the assignment's own subscript.
    """
    from ..language import memory_ops

    def tensor_operand(user: torch.fx.Node) -> torch.fx.Node | None:
        """The one tensor operand of a pointwise op of one tensor."""
        if user.op != "call_function" or torch.Tag.pointwise not in getattr(
            user.target, "tags", ()
        ):
            return None
        operands = [
            arg
            for arg in (*user.args, *user.kwargs.values())
            if isinstance(arg, torch.fx.Node)
            and isinstance(arg.meta.get("val"), torch.Tensor)
        ]
        return operands[0] if len(operands) == 1 else None

    def same(a: object, b: object) -> bool:
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(starmap(same, zip(a, b, strict=True)))
        if isinstance(a, slice) and isinstance(b, slice):
            return (
                same(a.start, b.start) and same(a.stop, b.stop) and same(a.step, b.step)
            )
        if isinstance(a, torch.fx.Node) or isinstance(b, torch.fx.Node):
            return a is b
        return type(a) is type(b) and a == b

    def is_the_copy(load: torch.fx.Node, store: torch.fx.Node) -> bool:
        return (
            load.target is memory_ops.load
            and store.target is memory_ops.store
            and bool(store.meta.get(SUBSCRIPT_ASSIGNMENT_META))
            and same(load.args[1], store.args[1])
            and (len(load.args) < 3 or load.args[2] is None)
            and (len(store.args) < 4 or store.args[3] is None)
        )

    if for_store:
        value = node.args[2]
        while isinstance(value, torch.fx.Node) and value.target is not memory_ops.load:
            value = tensor_operand(value)
        return isinstance(value, torch.fx.Node) and is_the_copy(value, node)
    pending = [node]
    copies = 0
    while pending:
        current = pending.pop()
        for user in current.users:
            if user.target is memory_ops.store and user.args[2] is current:
                if not is_the_copy(node, user):
                    return False
                copies += 1
            elif tensor_operand(user) is current:
                pending.append(user)
            else:
                return False
    return copies > 0


def _one_tile_pairs_with_itself(
    state: CodegenState,
    index: list[object],
    region: Sequence[int | torch.SymInt],
    assigned: torch.Tensor | None,
) -> bool:
    """Whether the region that a subscript through a tile's own index
    addresses, with the tile's block against itself (``[B, B]``), is the
    pairs that the value was typed for: where the tile's block is ONE
    element.

    What lands where changes with the block the tiles get, and not where
    that block is one element: the tile's block against itself is then the
    one pair.  That holds for one tile, whose loop visits each element once.
    Two tiles in blocks of one element still meet at every pair of
    elements, and so do a tile and an index tensor that no tile gives (a
    range, a host tensor), whose every element each block meets: the index
    tensors are the tile's own.  The block is the config's, or the one
    ``hl.tile(..., block_size=1)`` fixes: a kernel with that block alone
    was PyTorch's result at every config it has.

    ``assigned`` is the typed value of an assignment (``None`` for a load,
    whose result type propagation typed for the pairs).  Type propagation
    compared its rank with the pairs' and no dim, and blocks of one element
    broadcast whatever their place: the value has to be one that the pairs
    take on whole tensors, the tile's block where the pair stands and one
    element or the region's own dim elsewhere.  ``v[tile, tile]`` for the
    pairs behind a new axis is no such value (PyTorch raises).
    """
    env = CompileEnvironment.current()
    tiles = {
        tile.block_id
        for size in (*region, *(assigned.shape if assigned is not None else ()))
        if (tile := _tile_of_the_block(size)) is not None
    }
    if len(tiles) != 1:
        return False
    (block_id,) = tiles

    def own(size: int | torch.SymInt) -> bool:
        tile = _tile_of_the_block(size)
        return tile is not None and tile.block_id == block_id

    block = env.block_sizes[block_id].from_config(state.device_function.config)
    if not (isinstance(block, int) and block == 1) or not all(
        own(size) or env.known_equal(size, 1)
        for entry in index
        if isinstance(entry, torch.Tensor)
        for size in entry.shape
    ):
        return False
    if assigned is None:
        return True
    # The pairs' shape: the region with the run of the tile's dims as one.
    at = [position for position, size in enumerate(region) if own(size)]
    if not at or at != [*range(at[0], at[-1] + 1)]:
        return False
    pairs = [*region[: at[0] + 1], *region[at[-1] + 1 :]]

    def fits(size: int | torch.SymInt, dim: int | torch.SymInt) -> bool:
        if own(size):
            return own(dim)
        return env.known_equal(size, 1) or (not own(dim) and env.known_equal(size, dim))

    return len(assigned.shape) == len(pairs) and all(
        starmap(fits, zip(assigned.shape, pairs, strict=True))
    )


def _lane_length(
    state: CodegenState, size: int | torch.SymInt, *, slices: bool = False
) -> int | torch.SymInt:
    """``size``, a dim of an index tensor or of an operand, as the length of
    what gives it its lanes: the number of elements a tile loops over where
    ``size`` is the block of a tile that holds them all, and ``size`` itself
    otherwise.

    A tile's block is a lane source of its own while the loop has several
    blocks: which elements a lane holds changes from block to block.  Where
    one block holds the tile's whole extent, lane ``i`` holds element ``i``
    of that extent, as for a tensor of that many elements that no tile gives
    (a range, a host tensor), and the statement is the one on whole tensors.
    That is known only where both numbers are when the kernel is compiled:
    the extent an integer (static shapes, a literal), and the block the one
    this config gives the loop or the one ``hl.tile(..., block_size=...)``
    fixes.  The default config gives a small dim such a block (8 for six
    elements).

    With ``slices`` the dim of a full slice counts the same way: its lanes
    hold the whole dim unless the config rolls it into chunks.
    """
    info = _tile_of_the_block(size)
    if info is None and slices:
        env = CompileEnvironment.current()
        if (block_id := env.get_block_id(size)) is not None:
            info = env.block_sizes[block_id]
    if info is None or not isinstance(info.size, (int, torch.SymInt)):
        return size
    extent = info.numel
    block = info.from_config(state.device_function.config)
    if (
        isinstance(extent, sympy.Integer)
        and isinstance(block, int)
        and block >= int(extent)
    ):
        return int(extent)
    return size


def _tile_of_the_block(size: int | torch.SymInt) -> BlockSizeInfo | None:
    """The record of the loop's tile whose block ``size`` is; ``None`` for
    any other size (a number, the length of a slice or of a range)."""
    env = CompileEnvironment.current()
    block_id = env.get_block_id(size)
    if block_id is None:
        return None
    info = env.block_sizes[block_id]
    if info.reduction or not isinstance(
        info.block_size_source, (FixedBlockSizeSource, LoopSpecBlockSizeSource)
    ):
        return None
    return info


def _holds_the_lanes_of(size: int | torch.SymInt, dim: int | torch.SymInt) -> bool:
    """Whether ``size``, a dim of an operand, has the lanes of ``dim``, a
    dim of the region: the block of the same tile, or as many elements of
    a dim that no tile gives.  A tile's block is another dim's only as
    that tile's block, whatever its size.  A caller that counts a tile
    which one block holds whole as its extent passes both through
    ``_lane_length``."""
    env = CompileEnvironment.current()
    tile = _tile_of_the_block(size)
    if tile is not None:
        return env.get_block_id(dim) == tile.block_id
    return _tile_of_the_block(dim) is None and env.known_equal(size, dim)


def _aligned_index_tensors_pair_two_lane_sources(
    state: CodegenState,
    tensors: Sequence[torch.Tensor],
    broadcast_dims: int,
    further_dims: bool,
) -> bool:
    """Whether ``tensors``, the index tensors of a subscript that broadcast
    together aligned from the trailing end, pair the lanes of two sources in
    one of the two kinds of subscript that only the aligned layout compiles.

    Two index tensors with a dim of more than one element at one dim of the
    broadcast pair lane by lane there.  Lanes of one source pair element by
    element at every block size: the block of one tile, or dims of one
    length that no tile gives.  A tile's block beside a dim that no tile
    gives, and the blocks of two tiles, pair within a block: which elements
    meet changes with the block size, and the result is PyTorch's only
    where one block holds the tile (KNOWN_GAPS.md,
    tile-index-and-range-pair-by-block).

    The two kinds are the subscripts whose index expressions need the
    aligned layout to compile at all:

    - an index tensor of two dims or more with fewer dims than the
      broadcast, in a value with a dim outside the broadcast
      (``out[r[tile][None, None, :], a[None, :], :]``): its expansion keeps
      its own dims, where an expansion by the broadcast's dims named dims
      that it does not have;
    - as many index tensors as the broadcast has dims, two or more, each
      with at most one dim of more than one element, and a 1-D one that
      does not stand last (``[a, r[tile][None, :, None], a[None, :,
      None]]``): the 1-D one runs along the last dim, where a layout by
      the tensors' order ran it along the dim of its place.

    Any other subscript whose index tensors share a dim has the same index
    expressions with or without that layout and is left alone.  Which kind
    a subscript is goes by the tensors' types, whatever block the config
    gives a tile: a dim counts as one element only where it is known to be,
    and a tile's block never does.  Whether two lane sources meet goes by
    the config: a tile that its block holds whole is no source of its own
    (``_lane_length``) beside lanes of as many elements as its extent, and
    pairs with them element by element (a range of that extent, another
    such tile).  Beside a dim of another length it stays a source: PyTorch
    broadcasts a tile of one element and raises for any other length, where
    the block's lanes would pair under the tile's mask.
    """
    env = CompileEnvironment.current()

    def has_lanes(size: int | torch.SymInt) -> bool:
        return _tile_of_the_block(size) is not None or not env.known_equal(size, 1)

    placed = [t for t in tensors if t.ndim > 0]
    shorter = further_dims and any(1 < t.ndim < broadcast_dims for t in placed)
    by_order = (
        broadcast_dims >= 2
        and len(tensors) == broadcast_dims
        and all(sum(map(has_lanes, t.shape)) <= 1 for t in tensors)
        and any(
            t.ndim == 1 and place != broadcast_dims - 1
            for place, t in enumerate(tensors)
        )
    )
    if not (shorter or by_order):
        return False
    for dim in range(1, broadcast_dims + 1):
        # The lane sources at this dim: a tile's block id, or None for lanes
        # that no tile gives.
        sources: set[int | None] = set()
        lengths: list[int | torch.SymInt] = []
        # The tiles that one block holds whole, each with its extent.
        whole: list[tuple[int, int | torch.SymInt]] = []
        for t in placed:
            if t.ndim < dim or not has_lanes(t.size(-dim)):
                continue
            size = t.size(-dim)
            tile = _tile_of_the_block(size)
            if tile is None:
                # A range's or a slice's dim counts by its extent while the
                # config does not roll it into chunks.
                sources.add(None)
                lengths.append(_lane_length(state, size, slices=True))
                continue
            length = _lane_length(state, size)
            if _tile_of_the_block(length) is not None:
                sources.add(tile.block_id)
            else:
                whole.append((tile.block_id, length))
                lengths.append(length)
        sources.update(
            None
            if all(env.known_equal(length, other) for other in lengths)
            else block_id
            for block_id, length in whole
        )
        if len(sources) > 1:
            return True
    return False


def _operands_run_along_the_region(
    state: CodegenState, region: Sequence[int | torch.SymInt]
) -> bool:
    """Whether each tensor operand of the access being lowered (the value of
    a store or an atomic, an ``extra_mask``, the expected value of an
    ``hl.atomic_cas``) has only dims of ``region``, the shape the subscript
    addresses, beside dims of one element.

    A well-shaped operand has no other dim: it is broadcast to the region.
    One that has is a lane source of its own (``y[tile]`` stored through a
    range that no tile gives): the lowering compares no shape, so the kernel
    would run where the block size lets the two broadcast (a block of 1) and
    store one block's elements over the whole region, block after block.  A
    number has no dims.

    A dim that is a tile's block is the region's only as that tile's block.
    Its size says nothing: a block that the kernel fixes
    (``hl.tile(..., block_size=4)``) is a known number, equal to another
    tile's fixed block and to a dim of that many elements, and at a block of
    1 to a dim of one element, with other elements in its lanes.

    The block of a tile that holds its whole extent counts as that many
    elements (``_lane_length``), in an operand and in the region:
    ``y[tile]`` through a range of the tile's extent, or through a slice of
    that many elements, runs along it where one block holds the tile, and
    the statement is the one on whole tensors.
    """
    node = state.fx_node
    if node is None:
        return True
    env = CompileEnvironment.current()
    region = [_lane_length(state, dim, slices=True) for dim in region]

    def of_the_region(size: int | torch.SymInt) -> bool:
        size = _lane_length(state, size, slices=True)
        return (_tile_of_the_block(size) is None and env.known_equal(size, 1)) or any(
            _holds_the_lanes_of(size, dim) for dim in region
        )

    for operand in (*node.args[2:], *node.kwargs.values()):
        typed = operand.meta.get("val") if isinstance(operand, torch.fx.Node) else None
        if isinstance(typed, torch.Tensor) and not all(
            of_the_region(size) for size in typed.shape
        ):
            return False
    return True


def _an_operand_loses_dims_ahead_of_the_region(
    state: CodegenState, region: Sequence[int | torch.SymInt]
) -> bool:
    """Whether a tensor operand of the access being lowered (the operands
    that ``_operands_run_along_the_region`` reads) has dims ahead of
    ``region``, the shape the subscript addresses, that
    ``operand_without_leading_ones`` drops: each of them the literal 1, and
    the dims that stay the region's as they are typed (one element, or the
    lanes of the region's dim they lie along), not all of one element.

    Triton refuses such an operand as it is; without those dims the access
    is the one of the operand without them.  An operand whose dims that
    stay are not the region's keeps them all, and is Triton's error at
    every block size."""
    node = state.fx_node
    if node is None:
        return False

    def one(size: int | torch.SymInt) -> bool:
        return isinstance(size, int) and size == 1

    for operand in (*node.args[2:], *node.kwargs.values()):
        typed = operand.meta.get("val") if isinstance(operand, torch.fx.Node) else None
        if not isinstance(typed, torch.Tensor):
            continue
        extra = typed.ndim - len(region)
        if extra <= 0 or not all(one(size) for size in typed.shape[:extra]):
            continue
        trailing = typed.shape[extra:]
        if not all(one(size) for size in trailing) and all(
            one(size) or _holds_the_lanes_of(size, dim)
            for size, dim in zip(trailing, region, strict=True)
        ):
            return True
    return False


def _index_tensors_stand_together(index: Sequence[object]) -> bool:
    """Whether ``index`` holds two or more index tensors and nothing stands
    between them.

    This is no layout rule: where the dims of index tensors stand is
    decided by ``CompileEnvironment.tensor_indexer_broadcast_group`` alone.
    It answers a question about the scope of one refusal (an operand with a
    dim that the region does not have, in ``compute_per_dim_indexing``),
    which the group cannot: the group holds a set that has dims to lay out,
    so it is None for 0-d index tensors that stand together, alone or beside
    one 1-D index tensor (each then indexes as an integer does), as it is
    for index tensors that stand apart."""
    positions = [
        position for position, k in enumerate(index) if isinstance(k, torch.Tensor)
    ]
    return len(positions) > 1 and positions[-1] - positions[0] + 1 == len(positions)


def _is_a_call_of_store_or_prefetch(state: CodegenState) -> bool:
    """Whether the access being lowered is a call of ``hl.store`` (and no
    subscript assignment) or of ``hl.prefetch``: the two accesses that type
    propagation gives no result and compares with no region."""
    from ..language import memory_ops

    node = state.fx_node
    return node is not None and (
        node.target is memory_ops.prefetch
        or (
            node.target is memory_ops.store
            and not node.meta.get(SUBSCRIPT_ASSIGNMENT_META)
        )
    )


class SubscriptIndexing(NamedTuple):
    index_expr: ast.AST
    mask_expr: ast.AST
    # Track dimensions where we need to broadcast from size-1 to block_size
    broadcast_dims: tuple[tuple[int, int | torch.SymInt], ...] = ()
    # Per-dimension index expressions *before* stride multiplication.
    # index_expr is the combined flat offset (sum of dim_i * stride_i), but
    # epilogue fusion needs the individual dim_i values to emit per-dimension
    # index variables (x_epilogue{i}_{d}) that Inductor's store_output() uses
    # to build broadcast-aware range tree entries.
    dim_index_exprs: tuple[str, ...] = ()
    # Whether index_expr is block shaped. False when every block index landed on
    # a size-1 dimension, since those terms are dropped from the offset sum and
    # what remains is scalar.
    block_shaped_offset: bool = True
    # Whether each dim_index_exprs entry is block shaped rather than scalar.
    block_dims: tuple[bool, ...] = ()
    # A load's masks of the tiles it broadcasts size-1 dims onto
    broadcast_mask_expr: ast.AST | None = None

    def has_mask(self) -> bool:
        return not (
            isinstance(self.mask_expr, ast.Constant) and self.mask_expr.value is None
        )

    def needs_broadcast(self) -> bool:
        """Check if the loaded result needs broadcasting to match expected shape."""
        return len(self.broadcast_dims) > 0

    def broadcast_offset(
        self, state: CodegenState, output_size: list[int | torch.SymInt]
    ) -> ast.AST:
        """The offset, expanded over the size-1 dims a wider tile broadcasts
        onto, for a store: Triton broadcasts the stored value to the
        pointer's shape, not the reverse.  A scalar offset can be a
        constexpr, which ``tl.broadcast_to`` rejects, so it gets a block
        shaped zero added instead, like a load's."""
        if not self.needs_broadcast():
            return self.index_expr
        env = CompileEnvironment.current()
        shape_str = state.tile_strategy.shape_str(output_size)
        if self.block_shaped_offset:
            expand = env.backend.broadcast_to_expr("{offset}", shape_str)
        else:
            expand = (
                f"{{offset}} + {env.backend.zeros_expr(shape_str, env.index_type())}"
            )
        return expr_from_string(expand, offset=self.index_expr)

    @staticmethod
    def node_shape(node: torch.fx.Node) -> list[int | torch.SymInt]:
        """``compute_shape`` of the tensor a traced load or store subscripts
        (``args[0]``) by its subscript (``args[1]``).  Every node of the
        subscript, including slice bounds traced under dynamic shapes, is
        read as its traced value."""
        target = node.args[0]
        assert isinstance(target, torch.fx.Node)
        indices = torch.fx.node.map_arg(node.args[1], lambda index: index.meta["val"])
        return SubscriptIndexing.compute_shape(
            target.meta["val"], cast("list[object]", indices)
        )

    @staticmethod
    def result_shape(
        tensor: torch.Tensor, index: list[object]
    ) -> list[int | torch.SymInt]:
        """``compute_shape`` in type propagation, for an op whose result has
        the subscript's shape: ``hl.load``, the value an atomic returns.
        Like a subscript that is loaded or assigned
        (``TensorType._device_indexing_size``), such an op is refused by
        name through a subscript whose first index tensor stands again
        beside a 0-d index tensor and two or more 1-D index tensors with
        the lanes of two sources
        (``refuse_repeated_first_indexer_beside_a_zero_dim_index``), and
        where that tensor stands again among 1-D index tensors of which two
        are one tile's
        (``refuse_repeated_first_indexer_beside_one_tile_at_two_dims``)."""
        env = CompileEnvironment.current()
        env.refuse_repeated_first_indexer_beside_a_zero_dim_index(index)
        env.refuse_repeated_first_indexer_beside_one_tile_at_two_dims(index)
        return SubscriptIndexing.compute_shape(tensor, index)

    @staticmethod
    def compute_shape(
        tensor: torch.Tensor,
        index: list[object],
        state: CodegenState | None = None,
        *,
        hint: bool = False,
    ) -> list[int | torch.SymInt]:
        """The shape that ``tensor[index]`` addresses.

        ``hint``: the index is that of ``hl.prefetch``, which changes no
        result, so a kernel with one through a bool or a bool tensor computes
        what it computes without it, and refusing the entry would take a
        kernel that is right.  The entry keeps the reading it has here: the
        integer of the bool, the tensor's zeros and ones.  Every reader of a
        prefetch's index passes it: the fake, the lowering and the reduction
        roller."""
        assert isinstance(tensor, torch.Tensor)
        assert isinstance(index, (list, tuple)), index
        input_size = collections.deque(tensor.size())
        output_size: list[int | torch.SymInt] = []
        env = CompileEnvironment.current()
        group = env.tensor_indexer_broadcast_group(index)
        for position, k in enumerate(index):
            # A bool is an int to isinstance and a mask is a tensor, but
            # neither is an index.
            if not hint:
                refuse_bool_index_entry(k)
            if k is None:
                output_size.append(1)
            elif isinstance(k, int):
                input_size.popleft()
            elif (
                state is not None
                and (group is None or not isinstance(k, torch.Tensor))
                and (
                    tile_info := _get_tile_with_offset_info(k, state.fx_node, position)
                )
                is not None
            ):
                # Tensor marked as tile.index + offset
                # Always use block_size for consistency with type propagation
                # (see _device_indexing_size in type_info.py)
                input_size.popleft()
                output_size.append(tile_info.resolved_block_size_var(env))
            elif isinstance(k, torch.SymInt):
                input_size.popleft()
                if is_block_size_index(k):
                    # Always use block size for consistency with type propagation.
                    # This ensures shapes match what _device_indexing_size computes.
                    output_size.append(k)
                # Note: if not BlockSizeOrigin, this is a scalar index that eliminates the dim
            elif isinstance(k, slice):
                size = input_size.popleft()
                # Handle slices with steps
                slice_size = compute_slice_size(k, size)

                if not env.is_singleton_size(slice_size):
                    if is_block_size_index(slice_size) and (
                        tensor not in HostFunction.current().tensor_to_origin
                    ):
                        # A device value (e.g. a grid tile's ``tile.index``,
                        # whose load emits the tile's index) keeps the block
                        # for a slice spanning it, as _device_indexing_size
                        # does.  A reduction dim for it would be indexed by
                        # nothing yet still get a strategy (on CuTe, a thread
                        # axis whose threads all repeat the tile).  A host
                        # buffer sized by a block still needs one to index its
                        # slice.
                        output_size.append(slice_size)
                    # On backends that don't pad factory ops to
                    # power-of-2, keep concrete dims concrete so shape
                    # inference can prove equality with concretely-sized
                    # buffers (matches _device_indexing_size).  A tunable
                    # extent still needs a reduction dim.
                    elif (
                        not env.backend.pad_factory_tensors_to_power_of_2
                        and not env.is_tunable_extent(slice_size)
                    ):
                        output_size.append(env.try_concretize_symint(slice_size))
                    else:
                        rdim = env.allocate_reduction_dimension(slice_size)
                        output_size.append(rdim.var)
                else:
                    output_size.append(1)
            elif isinstance(k, torch.Tensor):
                input_size.popleft()
                if group is None:
                    output_size.extend(env.tensor_indexer_dims(k))
                elif position == group[0]:
                    output_size.extend(env.tensor_indexer_broadcast_shape(group[1]))
            else:
                raise exc.InvalidIndexingType(k)
        assert len(input_size) == 0, "invalid subscript"
        return output_size

    @staticmethod
    def with_index_lengths(
        result: torch.Tensor, index: Sequence[object]
    ) -> torch.Tensor:
        """Type a load or an atomic result with its address's live axes.

        Keep the physical shape for allocation. A logical length can be a
        scalar chosen by a branch, which cannot size a device allocation.
        """
        env = CompileEnvironment.current()
        shapes = env.logical_factory_shapes
        if not shapes or not any(
            isinstance(entry, torch.Tensor) and entry in shapes for entry in index
        ):
            return result
        rank, axes = index_axes(index)
        if rank != result.ndim:
            return result

        def lanes(pos: int) -> Padding | None:
            entry = index[pos]
            if (
                not isinstance(entry, torch.Tensor)
                or (logical := shapes.get(entry)) is None
            ):
                return None
            return tuple(
                LiveLength(_to_sympy(n), w if isinstance(w, int) else _to_sympy(w))
                if isinstance(n, torch.SymInt)
                and _to_sympy(n).free_symbols.intersection(env.logical_widths)
                else n
                if isinstance(n, int) and n > 1 and n.bit_count() != 1
                else None
                for n, w in zip(logical, entry.shape, strict=True)
            )

        lengths = padded_index_dims(result.shape, index, axes, lanes)
        if lengths is not None:
            shapes[result] = logical_shape(shapes.get(result, result.shape), lengths)
        return result

    @staticmethod
    def _needs_int64(fake_value: torch.Tensor) -> bool:
        storage_offset = fake_value.storage_offset()

        if not isinstance(storage_offset, int):
            return False
        # A symbolic layout has no storage length to compare. Asking for one
        # would guard ``numel == 0`` at the hints: at the placeholder sizes
        # of an Inductor lowering, a tensor of ``m - n`` elements is empty,
        # and the guard would make the trace take ``m`` for ``n``.
        if not all(
            isinstance(v, int) for v in (*fake_value.shape, *fake_value.stride())
        ):
            return False

        try:
            required = compute_required_storage_length(
                fake_value.shape,
                fake_value.stride(),
                storage_offset,
            )
        except Exception:
            return False

        if not isinstance(required, int):
            return False

        if abs(storage_offset) > torch.iinfo(torch.int32).max:
            return True

        max_offset = required - 1
        return max_offset > torch.iinfo(torch.int32).max

    @staticmethod
    def compute_per_dim_indexing(
        state: CodegenState,
        fake_value: torch.Tensor,
        index: list[object],
        extra_mask: ast.AST | None = None,
        *,
        for_store: bool = False,
        dtype: str | None = None,
        hint: bool = False,
        select_statements: bool = True,
        squeeze: frozenset[int] = frozenset(),
        output_order: Sequence[int] | None = None,
    ) -> PerDimIndexing:
        """Walk a subscript and return per-dimension index expressions and mask.

        This is the strategy-agnostic first phase of indexing: it computes
        individual dimension index strings and a combined mask expression.
        ``hint`` is ``compute_shape``'s: the index of ``hl.prefetch``.
        A size-1 dim indexed by a wider tile (or tensor index) broadcasts, so
        a load reads it without the tile's mask, which it returns as
        ``broadcast_mask_expr`` to zero the lanes past the tile's extent
        (masks shared by several index tensors also guard the others'
        offsets, so they stay in ``mask_expr``).  A store target never needs
        to broadcast (a valid store's dim covers the tile's extent), so
        ``for_store`` does not guard its dynamic sizes to 1; a dim known to be
        1 anyway (static, or guarded by a load) keeps the tile's mask, since
        every masked-off lane would otherwise write the same element.

        A scalar index that may be negative gets its select
        (``scalar_index_from_the_end``) as a statement under a new name.  With
        ``select_statements=False`` the select is an expression: the same
        subscript then has the same index text at every call, for a caller
        that compares the text of two accesses.

        ``squeeze`` names result dims that a one-wide tile indexes
        (``_unit_tile_dims``): their index is the tile's offset, a scalar,
        and the other dims' indices and masks are expanded to the rank
        without them.

        ``output_order`` lays the access out as ``permute(result,
        output_order)``: each index and mask lands on the dim its result dim
        moves to (``_PermutedExpansion``), so the offsets address the same
        elements in that order, and ``output_size`` is in that order too.
        Tensor indices, jagged tiles, an ``extra_mask`` and broadcast dims are
        not supported with it.
        """
        tile_strategy: TileStrategyDispatch | _PermutedExpansion = state.tile_strategy
        output_idx = 0
        index_values: list[str] = []
        # Parallel to index_values: whether that dimension's index is block shaped.
        block_dims: list[bool] = []
        mask_values: dict[str, None] = {}
        broadcast_masks: dict[str, None] = {}
        output_size = SubscriptIndexing.compute_shape(
            fake_value, index, state, hint=hint
        )
        _refuse_value_typed_for_a_paired_region(
            state, index, output_size, for_store=for_store
        )
        if output_order is not None:
            assert extra_mask is None
            tile_strategy = _PermutedExpansion(
                state.tile_strategy, output_size, output_order
            )
        squeezed_size = [s for i, s in enumerate(output_size) if i not in squeeze]

        def expand_at(position: int) -> str:
            """The expansion of an index or mask of result dim ``position``."""
            if not squeeze:
                return tile_strategy.expand_str(output_size, position)
            assert position not in squeeze
            return tile_strategy.expand_str(
                squeezed_size, position - sum(1 for i in squeeze if i < position)
            )

        env = CompileEnvironment.current()
        dtype = dtype or env.index_type()

        def scalar_index(expr: str) -> str:
            """The index of a squeezed dim, the tile's offset, a scalar, in
            the dtype the full-rank index ``offset + arange(...).to(dtype)``
            has: Triton promotes the offset (an int32 loop counter, or a
            root coordinate of either width) with a zero of the index dtype
            as it does with the ``arange``.  The default int32 index keeps
            the plain offset, which that promotion leaves as it is."""
            if dtype == env.backend.dtype_str(torch.int32):
                return f"({expr})"
            return f"(({expr}) + {env.backend.zeros_expr('[]', dtype)})"

        group = env.tensor_indexer_broadcast_group(index)
        assert group is None or not squeeze
        tensor_indexer_broadcast_dims = 0
        broadcast_lengths: dict[int, _IndexLengths] | None = None
        # Track dimensions where we need to broadcast from size-1 to block_size
        size1_broadcast_dims: list[tuple[int, int | torch.SymInt]] = []
        if group is not None:
            _, tensor_indexers = group
            tensor_indexer_broadcast_dims = len(
                env.tensor_indexer_broadcast_shape(tensor_indexers)
            )
            # The rule that gives the value its shape
            # (``tensor_indexer_broadcast_sources``): several 1-D indexers
            # get a dim each, any other set aligns at the last dim.
            is_cartesian = env.tensor_indexers_are_cartesian(tensor_indexers)
            if (
                env.logical_widths
                and env.has_padded_factories
                and len(tensor_indexers) > 1
                and not is_cartesian
            ):
                broadcast_lengths = _broadcast_index_lengths(state, index, output_size)
            # 1-D index tensors index a dim each.  A 0-d index tensor among
            # them makes the set broadcast together instead (the rule's
            # other arm): they then share one dim, lane by lane (KNOWN_GAPS.md,
            # zero-dim-index-counts-among-index-tensors).  The 1-D ones are
            # any: a tile's own index, one gathered through a tile, a range,
            # a host tensor.
            #
            # What is undecided is the pairing of lanes that two tiles
            # give, or a tile and a tensor that no tile gives: those pair
            # by the block, and which elements meet changes with the block
            # sizes.  Two kinds of such a subscript are refused, by name.
            # One whose value has dims outside that broadcast (a new axis,
            # a tile), where index expressions are tensors and are expanded
            # (Triton); a strategy with one index per thread (Metal) expands
            # nothing and compiles it, each thread storing at its own lanes.
            # And one whose first index tensor stands in it again.  This
            # is where it is refused for a lowering that pairs the lanes,
            # config by config: at a config whose blocks each hold their
            # tile the pairing is the statement on whole tensors, and the
            # subscript compiles.  (A backend whose lowering has no such
            # config refuses it where its shape is counted:
            # ``refuse_repeated_first_indexer_beside_a_zero_dim_index``.)
            #
            # The 1-D index tensors of ONE tile (one of them standing
            # twice, the tile's own index beside one gathered through it,
            # two gathered through it) pair lane by lane within the tile,
            # and tensors of one length that no tile gives (a range, a host
            # tensor) pair element by element: the same elements at every
            # block size, eager's.  Such a subscript is not refused.
            #
            # An operand counts as well: the value of a store or an atomic
            # and an ``extra_mask`` run along the region.  One with a dim
            # that the region does not have (a tile's block stored through
            # a range, the block of another tile than the index tensors')
            # is a second lane source, and the subscript is refused.
            placed = [t for t in tensor_indexers if t.ndim > 0]
            first_again = sum(t is tensor_indexers[0] for t in tensor_indexers) > 1
            further_dims = (
                tile_strategy.supports_index_rank_expansion()
                and tensor_indexer_broadcast_dims != len(output_size)
            )
            # A tile that one block holds whole is no lane source of its
            # own (``_lane_length``): its lanes are the elements of its
            # extent, in order, as a range's are.  The index tensors of two
            # such tiles of one extent pair element by element, and such a
            # tile's block is an operand along a range of that extent: the
            # statement on whole tensors.  A dim of six elements gets such a
            # block from the default config (8).
            lengths = [_lane_length(state, t.size(0)) for t in placed]
            lane_tiles = {env.get_block_id(length) for length in lengths}
            one_lane_source = (
                len(lane_tiles) == 1
                and (
                    None not in lane_tiles
                    or all(env.known_equal(length, lengths[0]) for length in lengths)
                )
                and _operands_run_along_the_region(state, output_size)
            )
            if (
                len(placed) < len(tensor_indexers)
                and env.tensor_indexers_are_cartesian(placed)
                and (further_dims or first_again)
                and not one_lane_source
            ):
                raise exc.BackendUnsupported(
                    env.backend_name,
                    "a 0-d index tensor beside two or more 1-D index tensors, "
                    "in a subscript whose value has further dims or whose "
                    "first index tensor stands twice: whether the 1-D index "
                    "tensors then pair up or index a dim each is not decided",
                )
            # An operand with dims of one element ahead of the region's
            # (``out[c, a, z] = y[tile][None, :]``) is Triton's own error as
            # it is.  Where ``operand_without_leading_ones`` drops them, the
            # access would be the paired one of the operand without them,
            # which at a block of one element stores one block's element
            # over the region (KNOWN_GAPS.md,
            # zero-dim-index-counts-among-index-tensors): a statement that
            # was an error would get a result that changes with the block
            # size.  It is refused, by name, where the lanes of two sources
            # pair; where one block holds the tile the dims are dropped and
            # the access is the statement on whole tensors.
            if (
                len(placed) < len(tensor_indexers)
                and env.tensor_indexers_are_cartesian(placed)
                and tile_strategy.supports_index_rank_expansion()
                and not one_lane_source
                and _an_operand_loses_dims_ahead_of_the_region(state, output_size)
            ):
                raise exc.BackendUnsupported(
                    env.backend_name,
                    "a 0-d index tensor beside two or more 1-D index tensors, "
                    "in an access with an operand that has dims ahead of the "
                    "region's: whether the 1-D index tensors then pair up or "
                    "index a dim each is not decided",
                )
            # Index tensors that align at the last dim pair their lanes
            # along it.  Where those are the lanes of two sources (a tile's
            # block beside a range, the blocks of two tiles) and one of the
            # index tensors has fewer dims than the others, what the
            # subscript selects depends on the block size: it is refused, by
            # name and at every block size.
            if (
                not is_cartesian
                and tile_strategy.supports_index_rank_expansion()
                and _aligned_index_tensors_pair_two_lane_sources(
                    state, tensor_indexers, tensor_indexer_broadcast_dims, further_dims
                )
            ):
                raise exc.BackendUnsupported(
                    env.backend_name,
                    "index tensors that broadcast together with the lanes of "
                    "two sources along one dim (a tile's block beside a tensor "
                    "that no tile gives, or the blocks of two tiles), where "
                    "one of them has fewer dims than the others "
                    "(`out[r[tile][None, None, :], a[None, :], :]`): the lanes "
                    "pair within a block, and which elements meet depends on "
                    "the block size",
                )
        # Nothing compares an operand's shape with the region of a subscript
        # in which an index tensor stands twice: an atomic's value, a load's
        # ``extra_mask`` or an assigned tensor with a dim that the region
        # does not have (a tile's block through a range that stands twice)
        # runs where the block size lets it broadcast (KNOWN_GAPS.md,
        # store-value-of-a-tiles-block-over-a-whole-dim).  Where the first
        # index tensor is the one that stands twice, such an access is an
        # error, by name.  (So is one in which two 1-D index tensors are one
        # tile's, when the kernel is bound, ``hl.store`` included:
        # ``refuse_repeated_first_indexer_beside_one_tile_at_two_dims``.)
        # A call of ``hl.store`` or ``hl.prefetch`` is left as it is.
        #
        # The scope is the subscript as its index tensors are read: 0-d
        # index tensors that stand together with the others count among
        # them (``_index_tensors_stand_together``; the group holds them only
        # where the set has dims to lay out), and one that stands apart is
        # read as an integer: the subscript is then the one with an integer
        # in its place, and is refused as that one is.
        together = group is not None or (
            _index_tensors_stand_together(index)
            and any(isinstance(k, torch.Tensor) and k.ndim == 0 for k in index)
        )
        read_index = (
            index
            if together
            else [
                0 if isinstance(k, torch.Tensor) and k.ndim == 0 else k for k in index
            ]
        )
        read_tensors = [k for k in read_index if isinstance(k, torch.Tensor)]
        if (
            sum(t is read_tensors[0] for t in read_tensors) > 1
            and (together or env.should_broadcast_tensor_indexers(read_index))
            and tile_strategy.supports_index_rank_expansion()
            and not _is_a_call_of_store_or_prefetch(state)
            and not _operands_run_along_the_region(state, output_size)
        ):
            raise exc.BackendUnsupported(
                env.backend_name,
                "an operand with a dim that the region does not have (a "
                "tile's block through a range), in a subscript whose first "
                "index tensor stands twice: nothing compares an operand's "
                "shape with the region",
            )
        if dtype == "tl.int32" and SubscriptIndexing._needs_int64(fake_value):
            raise exc.IndexOffsetOutOfRangeForInt32(env.index_dtype)

        def _is_size_one(size: int | torch.SymInt) -> bool:
            return env.known_equal(size, 1)

        def index_mask(position: int, axis: int, mask: str) -> str | None:
            if env.codegen_name != "triton":
                return mask
            flags: list[LiveLength] = []
            extent = lane_extent(
                _index_node(state, position), axis, role="index", selections=flags
            )
            if isinstance(extent, str):
                return None
            return selected_tile_mask(mask, flags, state.device_function, index=True)

        def handle_broadcast_tensor(
            position: int,
            index_elem: torch.Tensor,
            index_var: str,
            cur_output_idx: int,
        ) -> tuple[str, dict[str, None]]:
            assert tensor_indexer_broadcast_dims > 0
            assert group is not None
            tensor_idx = position - group[0]
            first_tensor_out_idx = (
                cur_output_idx
                if tensor_idx == 0
                else cur_output_idx - tensor_indexer_broadcast_dims
            )
            non_trivial_output_positions: list[int] = []
            pos: int | None
            # The tensor's dims align with the broadcast's at the trailing end.
            offset = max(0, tensor_indexer_broadcast_dims - index_elem.ndim)

            def own_dims_expand() -> str:
                """The tensor's own dims where they stand in the value, and
                ``None`` for every other dim: those of the broadcast it has
                not got, and the value's dims outside the broadcast.  Where
                the broadcast is the whole value the tensors need no
                expansion: they align at its last dim by themselves."""
                if tensor_indexer_broadcast_dims == len(output_size):
                    return ""
                return tile_strategy.expand_dims_str(
                    output_size, first_tensor_out_idx + offset, index_elem.ndim
                )

            if is_cartesian:
                pos = first_tensor_out_idx + tensor_idx
                single_output_dim = True
            else:
                # Find position(s) where this tensor contributes non-trivial dims
                non_trivial_output_positions = [
                    first_tensor_out_idx + offset + i
                    for i in range(index_elem.ndim)
                    if env.size_hint(index_elem.size(i)) != 1
                ]
                pos = (
                    non_trivial_output_positions[0]
                    if non_trivial_output_positions
                    else None
                )
                single_output_dim = len(non_trivial_output_positions) <= 1

            new_masks: dict[str, None] = {}
            # For each position, the blocks whose masks this index takes there
            masked_at: dict[int, set[int]] = {}
            if not non_trivial_output_positions and not is_cartesian:
                # An all-singleton tensor contributes a scalar index to the
                # shared advanced-index broadcast shape. Expand it across that
                # shape, but do not attach a tile mask to an arbitrary axis.
                expand = own_dims_expand()
                positions: list[int] = []
            elif single_output_dim:
                assert pos is not None
                if index_elem.ndim == 1:
                    expand = tile_strategy.expand_str(output_size, pos)
                else:
                    # Multi-dimensional tensor - expand to cover its positions with
                    # None for any leading/trailing dimensions from slices
                    expand = own_dims_expand()
                positions = [pos]
            else:
                # Multi-dim tensor with multiple non-trivial dims
                # Still need expansion for trailing/leading slice dimensions
                expand = own_dims_expand()
                positions = non_trivial_output_positions
            idx_val = f"({index_var}){expand}"
            # Every index masks the tile positions it covers (a later index may
            # cover positions an earlier one does not).  The masks also guard
            # the other indices' offsets, so even over a size-1 target dim,
            # which drops this index from the offset and broadcasts it over
            # these positions, they stay in the access's own mask, to whose
            # shape a load broadcasts its pointer.
            #
            # Which index tensors lie along a position is read from their
            # dims, aligned at the last one, as the value is typed.  The
            # index expressions are laid that way except for a 1-D index
            # tensor under ``is_cartesian``, which lies along the dim of its
            # place among the index tensors.
            aligned = not is_cartesian or all(t.ndim != 1 for t in tensor_indexers)
            for p in positions:
                # Several index tensors can share a position: they broadcast
                # together, as they do beside a 0-d index tensor.  The
                # position usually takes its size from the first non-unit
                # axis. Selected widths may need a larger common backing.
                # A tile's index tensor that does not type
                # it, behind another tile's or behind one that is no tile's,
                # brings padding lanes that hold no index of its tensor.  The
                # lines behind this loop give each index tensor the mask of
                # its own block along its own lanes; a jagged tile's mask
                # has no place along a dim that is shared, so that access
                # is refused.
                tiles: set[int] = set()
                sharing = 0
                tiled = 0
                if aligned:
                    for other in tensor_indexers:
                        dim = (
                            p
                            - first_tensor_out_idx
                            - max(0, tensor_indexer_broadcast_dims - other.ndim)
                        )
                        if (
                            not 0 <= dim < other.ndim
                            or env.size_hint(other.size(dim)) == 1
                        ):
                            continue
                        sharing += 1
                        if (tile := env.get_block_id(other.size(dim))) is not None:
                            tiled += 1
                            tiles.add(tile)
                if sharing > 1 and p < len(output_size):
                    jagged = [
                        tile
                        for tile in sorted(tiles)
                        if state.codegen.mask_var(tile) and env.is_jagged_tile(tile)
                    ]
                    if jagged and (len(tiles) > 1 or tiled < sharing):
                        # Its mask has a dim for each tile the jagged tile
                        # depends on, and the shared dim is one.  Index
                        # tensors that all run along the jagged tile itself
                        # share its lanes, which its mask covers below.
                        raise exc.InvalidJaggedTileUsage(
                            "its index shares one dim of the value with an "
                            "index tensor of another tile or of none (index "
                            "tensors that broadcast together, as beside a "
                            "0-d index tensor), where its mask has no place"
                        )
                own_axis = 0 if is_cartesian else p - first_tensor_out_idx - offset
                if (
                    p < len(output_size)
                    and (bid := env.get_block_id(output_size[p])) is not None
                    # A literal dimension can be normalized to a
                    # reduction block whose mask clips its padding.
                    # A *tile* mask belongs only to that tile's axes.
                    and (
                        env.codegen_name != "triton"
                        or env.block_sizes[bid].reduction
                        or env.get_block_id(index_elem.size(own_axis)) == bid
                    )
                    and (mv := state.codegen.mask_var(bid))
                    and (mv := index_mask(position, own_axis, mv))
                ):
                    masked_at.setdefault(p, set()).add(bid)
                    if env.is_jagged_tile(bid):
                        # Along this position: the tile may hold another one
                        # as well, through index tensors that are each a dim
                        # of their own.
                        expand_mask = tile_strategy.jagged_tile_expand_str(
                            env.jagged_tile_mask_shapes[bid], output_size, p
                        )
                        new_masks.setdefault(f"({mv}){expand_mask}")
                    else:
                        new_masks.setdefault(
                            f"({mv}){tile_strategy.expand_str(output_size, p)}"
                        )
            if _is_size_one(fake_value.size(len(index_values))):
                size1_broadcast_dims.extend(
                    (p, output_size[p])
                    for p in positions
                    if not _is_size_one(output_size[p])
                )
            # The masks above are those of the blocks that type the positions.
            # The index's own lanes need not be theirs: several index tensors
            # can share a position, which the first of them types, and an
            # index tensor of more dims keeps its own axes (aligned with the
            # broadcast's at the last one) wherever its masks were taken.
            # So each dim of the index brings the mask of its own block along
            # the axis its lanes lie on.  A mask that stands there already is
            # written once.  (A jagged tile's mask has a dim for each tile it
            # depends on and is placed by the lines above alone.)  A dim
            # whose lanes the index's code is not known to have, because
            # the lowering laid an operand's lanes out along another one
            # (``_dims_in_code``), brings no mask.
            ahead = max(0, tensor_indexer_broadcast_dims - index_elem.ndim)
            in_code = _dims_in_code(_index_node(state, position))
            lanes: dict[int, int] = {}
            for dim in range(index_elem.ndim):
                if env.size_hint(index_elem.size(dim)) == 1:
                    continue
                if in_code is not None and not in_code[dim]:
                    continue
                axis = (
                    pos if index_elem.ndim == 1 else first_tensor_out_idx + ahead + dim
                )
                if axis is None or axis >= len(output_size):
                    continue
                lanes[dim] = axis
                if (
                    (bid := env.get_block_id(index_elem.size(dim))) is not None
                    and not env.is_jagged_tile(bid)
                    and (mv := state.codegen.mask_var(bid))
                    and (mv := index_mask(position, dim, mv))
                ):
                    masked_at.setdefault(axis, set()).add(bid)
                    new_masks.setdefault(
                        f"({mv}){tile_strategy.expand_str(output_size, axis)}"
                    )
            # The padding lanes of a range: left out of its own mask only
            # where the masks this index takes on the axis they lie on hold
            # a reduction dim of the range's length.  The mask has the
            # index's rank: expand it like the index.
            iota_mask = _padded_iota_mask(
                state,
                position,
                {dim: masked_at.get(axis, set()) for dim, axis in lanes.items()},
                lambda _index: in_code,
                broadcast_lengths.get(position) if broadcast_lengths else None,
            )
            if iota_mask is not None:
                new_masks.setdefault(f"({iota_mask}{expand})")
            return idx_val, new_masks

        for n, k in enumerate(index):
            if k is None:
                output_idx += 1
            elif isinstance(k, int):
                if k < 0:
                    k += fake_value.size(len(index_values))
                block_dims.append(False)
                literal = state.device_function.literal_expr(k)
                # Counted back from a symbolic size, the index is a sum, which
                # the offset multiplies by the dim's stride.
                index_values.append(literal if isinstance(k, int) else f"({literal})")
            elif (group is None or not isinstance(k, torch.Tensor)) and (
                tile_info := _get_tile_with_offset_info(k, state.fx_node, n)
            ) is not None:
                # Tensor marked as tile.index + offset
                block_id = _resolve_codegen_block_id(state, tile_info.block_id)
                full_block_size = env.block_sizes[env.canonical_block_id(block_id)].var
                i = len(index_values)
                if not for_store:
                    env.resolve_broadcast_dim(
                        fake_value.size(i), block_id, tile_info.offset
                    )
                if output_idx in squeeze:
                    offset_expr = state.device_function.literal_expr(tile_info.offset)
                    block_dims.append(False)
                    index_values.append(
                        scalar_index(
                            f"({state.codegen.offset_var(block_id)}) + {offset_expr}"
                        )
                    )
                    output_idx += 1
                    continue
                expand = expand_at(output_idx)
                # Tensor size is 1 but the output has the tile's block size
                broadcast = _is_size_one(fake_value.size(i)) and not _is_size_one(
                    output_size[output_idx]
                )
                block_dims.append(True)
                if tile_info.block_size is not None and not env.known_equal(
                    tile_info.block_size, full_block_size
                ):
                    base_offset = state.codegen.offset_var(block_id)
                    start_expr = state.device_function.literal_expr(tile_info.offset)
                    block_size_expr = state.device_function.literal_expr(
                        tile_info.block_size
                    )
                    index_expr = (
                        f"(({base_offset}) + {start_expr} + "
                        f"tl.arange(0, {block_size_expr}).to({dtype}))"
                    )
                    index_values.append(f"{index_expr}{expand}")
                    # An epilogue-subtile piece of the tile: mask it like the
                    # tile, by its lanes' place in the loop (not shifted by the
                    # store's own offset) against the loop's end
                    if state.codegen.mask_var(block_id) and (
                        not _is_size_one(fake_value.size(i)) or broadcast
                    ):
                        end = (
                            state.codegen.active_device_loops[block_id][-1]
                            .block_id_to_info[block_id]
                            .end_var_name
                        )
                        assert end is not None
                        if tile_info.mask_offset is not None:
                            mask_start = state.device_function.literal_expr(
                                tile_info.mask_offset
                            )
                            tile_expr = (
                                f"(({base_offset}) + {mask_start} + "
                                f"tl.arange(0, {block_size_expr}).to({dtype}))"
                            )
                        else:
                            tile_expr = index_expr
                        masks = (
                            broadcast_masks
                            if broadcast and not for_store
                            else mask_values
                        )
                        masks.setdefault(f"({tile_expr} < {end}){expand}")
                else:
                    index_var = state.codegen.index_var(block_id)
                    offset_expr = state.device_function.literal_expr(tile_info.offset)
                    index_values.append(f"(({index_var}) + {offset_expr}){expand}")
                    # Use the same mask as the underlying tile
                    if (mask := state.codegen.mask_var(block_id)) and (
                        not _is_size_one(fake_value.size(i)) or broadcast
                    ):
                        masks = (
                            broadcast_masks
                            if broadcast and not for_store
                            else mask_values
                        )
                        masks.setdefault(f"({mask}){expand}")
                if broadcast:
                    size1_broadcast_dims.append((output_idx, output_size[output_idx]))
                output_idx += 1
            elif isinstance(k, torch.SymInt):
                if (origin := _block_size_origin(k)) is not None:
                    block_id = _resolve_codegen_block_id(state, origin.block_id)
                    i = len(index_values)
                    if not for_store:
                        env.resolve_broadcast_dim(fake_value.size(i), block_id)
                    if output_idx in squeeze:
                        block_dims.append(False)
                        index_values.append(
                            scalar_index(state.codegen.offset_var(block_id))
                        )
                        output_idx += 1
                        continue
                    index_var = state.codegen.index_var(block_id)
                    expand = expand_at(output_idx)
                    broadcast = _is_size_one(fake_value.size(i)) and not _is_size_one(
                        output_size[output_idx]
                    )
                    block_dims.append(True)
                    index_values.append(f"({index_var}){expand}")
                    if (mask := state.codegen.mask_var(block_id)) and (
                        not _is_size_one(fake_value.size(i)) or broadcast
                    ):
                        if env.is_jagged_tile(block_id):
                            # Along this position: a jagged tile can stand
                            # in a subscript twice.
                            expand = tile_strategy.jagged_tile_expand_str(
                                env.jagged_tile_mask_shapes[block_id],
                                output_size,
                                output_idx,
                            )
                        masks = (
                            broadcast_masks
                            if broadcast and not for_store
                            else mask_values
                        )
                        masks.setdefault(f"({mask}){expand}")
                    if broadcast:
                        size1_broadcast_dims.append(
                            (output_idx, output_size[output_idx])
                        )
                    output_idx += 1
                else:
                    # When the index is a scalar (no BlockSizeOrigin), the corresponding dim is eliminated.
                    ast_index = state.ast_args[1]
                    if isinstance(ast_index, (list, tuple)) and isinstance(
                        ast_index[n], ast.AST
                    ):
                        val = state.codegen.lift(ast_index[n], prefix="index").id
                    else:
                        val = state.device_function.literal_expr(k)
                    size = fake_value.size(len(index_values))
                    # The offset has no term for a dim of one element
                    # (``create``, and most other readers of these indexes):
                    # there the select is an expression, written out by a
                    # reader that uses it and by no one else.
                    val = scalar_index_from_the_end(
                        state,
                        k,
                        val,
                        size,
                        statement=select_statements and not _is_size_one(size),
                    )
                    block_dims.append(False)
                    index_values.append(f"({val})")
            elif isinstance(k, slice):
                expand = expand_at(output_idx)
                size = fake_value.size(len(index_values))
                start = k.start if k.start is not None else 0

                # Handle slices with steps
                if k.step is not None and k.step != 1:
                    # For strided slices, we need to generate: start + index * step
                    step = k.step
                    slice_size = compute_slice_size(k, size)

                    if not env.is_singleton_size(slice_size):
                        rdim = env.allocate_reduction_dimension(slice_size)
                        block_idx = rdim.block_id
                        if _has_active_codegen_block(state, block_idx):
                            base_index_expr = state.codegen.index_var(block_idx)
                            mask_expr = state.codegen.mask_var(block_idx)
                        else:
                            base_index_expr, mask_expr = _inactive_slice_index_expr(
                                state, block_idx, slice_size, dtype
                            )
                        # Generate strided index: start + index * step
                        start_expr = state.device_function.literal_expr(start)
                        block_dims.append(True)
                        index_values.append(
                            f"({start_expr} + ({base_index_expr}) * {step}){expand}"
                        )
                        if mask_expr is not None:
                            mask_values.setdefault(f"({mask_expr}){expand}")
                    else:
                        start_expr = state.device_function.literal_expr(start)
                        block_dims.append(False)
                        index_values.append(
                            _size_one_slice_index(start_expr, expand, dtype)
                        )
                else:
                    slice_size = compute_slice_size(k, size)
                    if not _is_size_one(slice_size):
                        rdim = env.allocate_reduction_dimension(slice_size)
                        block_idx = rdim.block_id
                        if _has_active_codegen_block(state, block_idx):
                            index_var = state.codegen.index_var(block_idx)
                            mask_expr = state.codegen.mask_var(block_idx)
                        else:
                            index_var, mask_expr = _inactive_slice_index_expr(
                                state, block_idx, slice_size, dtype
                            )
                        start_expr = state.device_function.literal_expr(start)
                        block_dims.append(True)
                        index_values.append(f"({start_expr} + ({index_var})){expand}")
                        if mask_expr is not None:
                            mask_values.setdefault(f"({mask_expr}){expand}")
                    else:
                        start_expr = state.device_function.literal_expr(start)
                        block_dims.append(False)
                        index_values.append(
                            _size_one_slice_index(start_expr, expand, dtype)
                        )
                output_idx += 1
            elif isinstance(k, torch.Tensor):
                ast_index = state.ast_args[1]
                assert isinstance(ast_index, (list, tuple))
                cur_output_idx = output_idx
                if group is not None and n == group[0]:
                    output_idx += tensor_indexer_broadcast_dims
                if k.ndim == 0:
                    # A scalar broadcasts in the pointer sum without being sliced.
                    index_var = _indexer_in_index_dtype(
                        state,
                        k,
                        _scalar_tensor_index_expr(state, k, ast_index[n]),
                        dtype,
                    )
                    block_dims.append(False)
                    index_values.append(f"({index_var})")
                    continue
                operand = ast_index[n]
                if (
                    broadcast_lengths
                    and n in broadcast_lengths
                    and (
                        any(broadcast_lengths[n].singletons)
                        or broadcast_lengths[n].widths
                    )
                ):
                    from .triton.tracing_ops import broadcast_selected_singletons

                    source = _index_node(state, n)
                    assert isinstance(source, torch.fx.Node)
                    operand = broadcast_selected_singletons(
                        state.codegen,
                        source,
                        operand,
                        lengths=broadcast_lengths[n].singletons,
                        widths=broadcast_lengths[n].widths,
                    )
                index_var = _indexer_in_index_dtype(
                    state, k, state.codegen.lift(operand, prefix="index").id, dtype
                )
                # Use broadcast handling for: multiple tensors, or single tensor with ndim > 1
                if group is not None:
                    idx_val, new_masks = handle_broadcast_tensor(
                        n, k, index_var, cur_output_idx
                    )
                    block_dims.append(True)
                    index_values.append(idx_val)
                    mask_values.update(new_masks)
                    continue

                expand = (
                    tile_strategy.expand_str(output_size, output_idx)
                    if k.ndim < len(output_size)
                    else ""
                )
                block_dims.append(True)
                index_values.append(f"({index_var}){expand}")
                mask_block_id = (
                    env.get_block_id(output_size[output_idx])
                    if output_idx < len(output_size)
                    else None
                )
                # A size-1 target dim drops this index from the offset, which
                # then broadcasts over the index's output dims.
                size_one = _is_size_one(fake_value.size(len(index_values) - 1))
                # The one mask this entry takes is that of its first dim's
                # position.
                own_mask_blocks: dict[int, set[int]] = {}
                if (
                    mask_block_id is not None
                    and (mask_var := state.codegen.mask_var(mask_block_id))
                    and (mask_var := index_mask(n, 0, mask_var))
                ):
                    masks = (
                        broadcast_masks if size_one and not for_store else mask_values
                    )
                    masks.setdefault(f"({mask_var}){expand}")
                    own_mask_blocks[0] = {mask_block_id}
                if size_one:
                    size1_broadcast_dims.extend(
                        (p, output_size[p])
                        for p in range(output_idx, output_idx + k.ndim)
                        if not _is_size_one(output_size[p])
                    )
                iota_mask = _padded_iota_mask(state, n, own_mask_blocks, _dims_in_code)
                if iota_mask is not None:
                    masks = (
                        broadcast_masks if size_one and not for_store else mask_values
                    )
                    masks.setdefault(f"({iota_mask}{expand})")

                output_idx += k.ndim
            else:
                raise exc.InvalidIndexingType(type(k))
        assert len(output_size) == output_idx
        assert len(index_values) == fake_value.ndim
        assert len(block_dims) == len(index_values)

        kwargs = {}
        if extra_mask is not None:
            mask_values.setdefault("{_extra_mask}")
            kwargs["_extra_mask"] = extra_mask
        if isinstance(tile_strategy, _PermutedExpansion):
            assert not size1_broadcast_dims, size1_broadcast_dims
            output_size = tile_strategy.permuted_size
        return PerDimIndexing(
            tuple(index_values),
            expr_from_string("&".join(mask_values) or "None", **kwargs),
            tuple(size1_broadcast_dims),
            output_size,
            tuple(block_dims),
            expr_from_string("&".join(broadcast_masks)) if broadcast_masks else None,
        )

    @staticmethod
    def create(
        state: CodegenState,
        fake_value: torch.Tensor,
        index: list[object],
        extra_mask: ast.AST | None = None,
        *,
        for_store: bool = False,
        wide_offsets: bool = False,
        hint: bool = False,
        select_statements: bool = True,
        squeeze: frozenset[int] = frozenset(),
        output_order: Sequence[int] | None = None,
    ) -> SubscriptIndexing:
        env = CompileEnvironment.current()
        dtype = env.backend.dtype_str(torch.int64) if wide_offsets else env.index_type()
        per_dim = SubscriptIndexing.compute_per_dim_indexing(
            state,
            fake_value,
            index,
            extra_mask,
            for_store=for_store,
            dtype=dtype,
            hint=hint,
            select_statements=select_statements,
            squeeze=squeeze,
            output_order=output_order,
        )

        def _is_size_one(size: int | torch.SymInt) -> bool:
            return env.known_equal(size, 1)

        # A size-1 dimension, or one indexed by the literal 0, contributes offset
        # 0, so its term is dropped and this offset requests no stride for it.
        # That also drops its shape, so track whether a block shaped term survives.
        index_expr = []
        block_shaped = False
        for i, idx in enumerate(per_dim.dim_index_exprs):
            if idx != "0" and not _is_size_one(fake_value.size(i)):
                stride = state.device_function.tensor_stride(fake_value, i).name
                if wide_offsets:
                    # Descriptor coordinates are Int32; the strided storage
                    # address of a live fallback lane need not fit that width.
                    idx = env.backend.cast_expr(idx, dtype)
                index_expr.append(f"{idx} * {stride}")
                block_shaped |= per_dim.block_dims[i]
        if not index_expr:
            shape = [s for i, s in enumerate(per_dim.output_size) if i not in squeeze]
            shape_str = state.tile_strategy.shape_str(shape)
            index_expr.append(env.backend.zeros_expr(shape_str, dtype))
            block_shaped = bool(shape)
        return SubscriptIndexing(
            expr_from_string("+".join(index_expr)),
            per_dim.mask_expr,
            per_dim.broadcast_dims,
            per_dim.dim_index_exprs,
            block_shaped,
            per_dim.block_dims,
            per_dim.broadcast_mask_expr,
        )


@dataclasses.dataclass
class BlockedSubscriptIndexing:
    """Indexing used for block_ptr and tensor_descriptor"""

    base: torch.Tensor

    # properties of the loaded block
    offsets: list[str] = dataclasses.field(default_factory=list)
    block_shape: list[int | torch.SymInt] = dataclasses.field(default_factory=list)
    reshaped_size: list[int | torch.SymInt] = dataclasses.field(default_factory=list)
    proven_descriptor_axes: set[int] = dataclasses.field(default_factory=set)
    # Dims whose offset derives from a root block with Int64 coordinates
    # (TileStrategy.wide_root_blocks); recorded with prove_origins.
    wide_axes: set[int] = dataclasses.field(default_factory=set)
    aligned_descriptor_axes: set[int] = dataclasses.field(default_factory=set)
    # Per dim whose index can wrap inside of the box: the lanes ahead of that
    # (``_lanes_ahead_of_a_wrap``).  The others are 2**32 lower than the box has them.
    lanes_ahead_of_wrap: dict[int, str] = dataclasses.field(default_factory=dict)
    # A tile wider than 1 landed on a size-1 dim, which the block holds as 1
    broadcasts_tile: bool = False
    # Per such dim: its index in ``block_shape``, the tile's block size and id.
    broadcast_dims: list[tuple[int, int | torch.SymInt, int]] = dataclasses.field(
        default_factory=list
    )

    def needs_pointer(self) -> bool:
        """Whether pointer indexing must stand in: the block holds a broadcast
        tile dim as 1, so it cannot be reshaped into the tile (a scalar index
        may also have dropped a dim) and a store needs the tile's mask, or the
        block is a single element, which Triton's block pointer rewrite
        crashes on."""
        env = CompileEnvironment.current()
        return self.broadcasts_tile or all(
            env.known_equal(size, 1) for size in self.block_shape
        )

    def pad_overshoot(self) -> bool:
        """Widen the box over broadcast dims whose tile spans a one-element
        extent (a matmul block overshooting a size-1 dim): TMA zero-fills a
        load's padded lanes and drops a store's, as the pointer path's mask
        would.  False (box unchanged) if a wider loop indexes a broadcast dim."""
        env = CompileEnvironment.current()
        sizes = [
            env.block_sizes[env.canonical_block_id(block_id)].size
            for _, _, block_id in self.broadcast_dims
        ]
        if not all(
            isinstance(size, (int, torch.SymInt)) and env.known_equal(size, 1)
            for size in sizes
        ):
            return False
        for dim, block_size, _ in self.broadcast_dims:
            self.block_shape[dim] = block_size
        self.broadcasts_tile = False
        return True

    def make_block_ptr(self, state: CodegenState) -> ast.AST:
        name = state.device_function.tensor_arg(self.base).name
        fn = state.device_function
        shape = ", ".join(
            [fn.tensor_size(self.base, i).name for i in range(self.base.ndim)]
        )
        strides = ", ".join(
            [fn.tensor_stride(self.base, i).name for i in range(self.base.ndim)]
        )
        block_shape = state.tile_strategy.shape_str(self.block_shape)
        # Before Triton 3.8, block pointers take Int32 offsets only: narrow
        # the offsets of roots with Int64 coordinates, which the caller keeps
        # only where narrows_wide_offsets shows the cast exact.
        offsets = "[{}]".format(
            ", ".join(
                f"tl.cast({off}, tl.int32)" if dim in self.wide_axes else off
                for dim, off in enumerate(self.offsets)
            )
        )
        return expr_from_string(
            f"tl.make_block_ptr({name}, [{shape}], [{strides}], {offsets}, {block_shape}, {self.order!r})",
        )

    def narrows_wide_offsets(self) -> bool:
        """Whether each offset of a root with Int64 coordinates
        (``wide_axes``, recorded before Triton 3.8) narrows to Int32 exactly:
        its origin is proven inside its dim, and the dim fits Int32. Else the
        caller uses pointer indexing within the tensor's bounds: narrowed, a
        distant origin of 2**32 would land on element 0."""
        return all(
            dim in self.proven_descriptor_axes and self._dim_fits_int32(dim)
            for dim in self.wide_axes
        )

    def _dim_fits_int32(self, dim: int) -> bool:
        """Whether every coordinate inside ``dim`` of the base fits Int32: a
        size proven below 2**31, or the size of an argument's dim under an
        Int32 index dtype, which ``_resolve_index_widths`` chooses only when
        each argument fits (and no wide empty argument widens the grid). The
        index dtype does not bound other sizes of a tensor the kernel
        allocates."""
        size = self.base.size(dim)
        if _tensor_dimension_fits_int32(size):
            return True
        env = CompileEnvironment.current()
        if env.index_dtype != torch.int32 or env.wide_empty_grid:
            return False
        expr = _to_sympy(size)
        return any(
            _to_sympy(arg_size) == expr
            for arg in pytree.tree_leaves(dict(HostFunction.current().params.arguments))
            if isinstance(arg, torch.Tensor)
            for arg_size in arg.size()
        )

    def tensor_descriptor(self, state: CodegenState) -> str:
        return self.tensor_descriptor_arg(state).name

    def tensor_descriptor_arg(
        self,
        state: CodegenState,
        *,
        dynamic_bounds: Mapping[int, ast.AST] | None = None,
    ) -> TensorDescriptorArg:
        return state.device_function.tensor_descriptor_arg(
            self.base, self.block_shape, dynamic_bounds=dynamic_bounds
        )

    def offsets_str(self) -> str:
        return f"[{', '.join(self.offsets)}]"

    def offsets_str_permuted(
        self, state: CodegenState, desc_arg: TensorDescriptorArg | None = None
    ) -> str:
        """Get offsets string with permutation applied if needed."""
        if desc_arg is None:
            desc_arg = self.tensor_descriptor_arg(state)
        offsets = self.offsets
        if desc_arg.permutation is not None:
            offsets = [offsets[i] for i in desc_arg.permutation]
        return f"[{', '.join(f'tl.cast({off}, tl.int32)' for off in offsets)}]"

    def descriptor_box_live(
        self,
        state: CodegenState,
        dynamic_bound_vars: Mapping[int, tuple[str, str]] | None = None,
    ) -> str | None:
        """A live box overlaps each descriptor axis before narrowing its origin."""
        terms = []
        for dim, (off, width) in enumerate(
            zip(self.offsets, self.block_shape, strict=True)
        ):
            bound = dynamic_bound_vars.get(dim) if dynamic_bound_vars else None
            if dim in self.proven_descriptor_axes and bound is None:
                continue
            span = state.device_function.literal_expr(width)
            if bound is not None:
                raw_bound, desc_bound = bound
                # A non-positive dynamic bound masks every non-negative lane;
                # comparing ``off`` against ``desc_bound >= 1`` keeps unsigned
                # origins safe while ``raw_bound > 0`` excludes empty bounds.
                own = [
                    f"(({raw_bound}) > 0)",
                    f"(({off}) < ({desc_bound}))",
                    f"(tl.cast(({off}), tl.int64) > -({span}))",
                ]
            else:
                size = state.device_function.tensor_size(self.base, dim).name
                # Compare the upper limit before casting (an index can be UInt64).
                # A live origin then lies in (-span, size), both representable.
                own = [
                    f"(({off}) < ({size}))",
                    f"(tl.cast(({off}), tl.int64) > -({span}))",
                ]
            if (ahead := self.lanes_ahead_of_wrap.get(dim)) is not None:
                # The lanes ahead of the wrap overlap it, or those behind it, the first of
                # which is 2**32 lower. (With the cast: Triton refuses 2**32 beside a
                # dynamic size, which is an int32 argument, and beside an origin that is a
                # number.)
                size = state.device_function.tensor_size(self.base, dim).name
                own.append(f"(tl.cast(({off}), tl.int64) > -({ahead}))")
                first = f"tl.cast(({off}), tl.int64) - 4294967296 + ({ahead})"
                behind = f"({first} < ({size})) & ({first} > ({ahead}) - ({span}))"
                own = [f"(({' & '.join(own)}) | (({ahead}) < ({span})) & {behind})"]
            terms.extend(own)
        return " & ".join(terms) or None

    def descriptor_lane_mask(self, state: CodegenState) -> ast.AST:
        """Preserve TMA's zero-fill/drop for individual lanes of a partial box."""
        masks = []
        for dim, (off, width) in enumerate(
            zip(self.offsets, self.block_shape, strict=True)
        ):
            size = state.device_function.tensor_size(self.base, dim).name
            w = state.device_function.literal_expr(width)
            subs = ", ".join(":" if i == dim else "None" for i in range(self.ndim))
            lane = f"(tl.cast(({off}), tl.int64) + tl.arange(0, {w})[{subs}])"
            if (ahead := self.lanes_ahead_of_wrap.get(dim)) is not None:
                behind = f"tl.arange(0, {w})[{subs}] >= ({ahead})"
                lane = f"({lane} - tl.where({behind}, 4294967296, 0))"
            masks.append(f"(({lane} >= 0) & ({lane} < {size}))")
        return self.reshape_load(state, expr_from_string(" & ".join(masks)))

    def bounded_lane_mask(
        self, state: CodegenState, extra_mask: ast.AST | None
    ) -> ast.AST:
        """``descriptor_lane_mask`` under ``extra_mask``: the mask with which
        a pointer access (``PointerIndexingStrategy(wide_offsets=True)``)
        does what the descriptor access does."""
        lane_mask = self.descriptor_lane_mask(state)
        if extra_mask is None:
            return lane_mask
        return expr_from_string(
            "({lane_mask}) & ({extra_mask})",
            lane_mask=lane_mask,
            extra_mask=extra_mask,
        )

    def native_descriptor_box(self, state: CodegenState) -> str | None:
        # The descriptor layout proves every non-contiguous stride and the
        # base address are 16-byte aligned; only the contiguous offset remains.
        layout = CompileEnvironment.current().tensor_descriptor_layout_signature(
            self.base
        )
        assert layout is not None and layout[0] is not None
        axis = layout[0]
        align = 16 // self.base.element_size()
        # An intersecting box can begin before the tensor. A negative origin,
        # even an aligned one, is not a valid hardware TMA address.
        terms = [
            f"(({off}) >= 0)"
            for dim, off in enumerate(self.offsets)
            if dim not in self.proven_descriptor_axes
            # On a width-one axis, the enclosing overlap guard proves >= 0.
            and not CompileEnvironment.current().known_equal(self.block_shape[dim], 1)
        ]
        if axis not in self.aligned_descriptor_axes and align != 1:
            terms.append(f"(({self.offsets[axis]}) % {align} == 0)")
        # No box has a lane that is 2**32 below the one ahead of it.  One that starts in the
        # tensor still serves such an index if its own lanes behind the wrap lie past the
        # tensor's end: neither those nor the index's are in the tensor.
        for dim, ahead in self.lanes_ahead_of_wrap.items():
            off = self.offsets[dim]
            width = state.device_function.literal_expr(self.block_shape[dim])
            size = state.device_function.tensor_size(self.base, dim).name
            end = f"tl.cast(({off}), tl.int64) + ({ahead})"
            past_end = f"(({off}) < ({size})) & ({end} >= ({size}))"
            terms.append(f"((({ahead}) >= ({width})) | ({past_end}))")
        return " & ".join(terms) or None

    def guarded_descriptor_store(
        self,
        state: CodegenState,
        op: ast.AST,
        fallback: Callable[[], ast.AST],
        dynamic_bound_vars: Mapping[int, tuple[str, str]] | None = None,
    ) -> ast.AST:
        native = self.native_descriptor_box(state)
        live = self.descriptor_box_live(state, dynamic_bound_vars)
        if not native and not live:
            return op
        stmt: ast.stmt = ast.Expr(value=cast("ast.expr", op))
        if native:
            stmt = ast.If(
                test=cast("ast.expr", expr_from_string(native)),
                body=[stmt],
                orelse=[ast.Expr(value=cast("ast.expr", fallback()))],
            )
        if live:
            stmt = ast.If(
                test=cast("ast.expr", expr_from_string(live)), body=[stmt], orelse=[]
            )
        state.add_statement(stmt)
        return ast.Constant(value=None)

    @property
    def ndim(self) -> int:
        return self.base.ndim

    @property
    def order(self) -> list[int]:
        hint = CompileEnvironment.current().size_hint
        stride = sorted([(hint(s), -i, i) for i, s in enumerate(self.base.stride())])
        result = [-1 for _ in stride]
        for order, (_, _, i) in enumerate(stride):
            result[i] = order
        return result

    def boundary_check(self, state: CodegenState) -> str:
        result = []
        for order, size in enumerate(self.block_shape):
            if not (isinstance(size, int) and size == 1):
                # TODO(jansel): we should be able to filter with something like:
                # block_idx = TileStrategy.get_block_index(size)
                # if block_idx is None or state.tile_strategy.need_mask(block_idx):
                result.append(order)
        if result:
            return repr(result)
        return "None"

    def need_reshape(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Constant):
            # Don't reshape scalar constants - they will be broadcast automatically
            return False
        if len(self.reshaped_size) != len(self.block_shape):
            return True
        env = CompileEnvironment.current()
        for a, b in zip(self.reshaped_size, self.block_shape, strict=True):
            if not env.known_equal(a, b):
                return True
        return False

    def reshape_load(self, state: CodegenState, node: ast.AST) -> ast.AST:
        if not self.need_reshape(node):
            return node
        shape = state.tile_strategy.shape_str(self.reshaped_size)
        return expr_from_string(f"tl.reshape({{node}}, {shape})", node=node)

    def reshape_store(self, state: CodegenState, node: ast.AST) -> ast.AST:
        if not self.need_reshape(node):
            return node
        shape = state.tile_strategy.shape_str(self.block_shape)
        return expr_from_string(f"tl.reshape({{node}}, {shape})", node=node)

    @staticmethod
    def is_supported(
        state: CodegenState,
        fake_tensor: torch.Tensor,
        index: list[object],
        *,
        allow_descriptor_coordinates: bool = False,
        for_store: bool = False,
    ) -> bool:
        def tile_overruns_loop(block_index: int, size: int | torch.SymInt) -> bool:
            """Whether a tile of the loop may reach past the loop's end into the
            dim it indexes: the loop ends short of the dim and its tiles are not
            all whole.  The block is only bounded by the dim, so a store would
            write past the loop, and a load whose masked value matters would
            read data there instead of 0."""
            loop_state = state.codegen.active_device_loops[block_index][-1]
            info = loop_state.block_id_to_info.get(block_index)
            if info is None:
                return False
            if state.codegen.mask_var(block_index) is None:
                # The tile strategy proved every tile whole (the loop's extent
                # is a multiple of the block size): it masks nothing.
                return False
            if for_store:
                return not info.is_end_matching_keyed(size)
            assert state.fx_node is not None
            return "masked_value" in state.fx_node.meta and not info.is_end_matching(
                size
            )

        def slice_overruns(k: slice, size: int | torch.SymInt) -> bool:
            """``tile_overruns_loop`` for a slice: whether a block may reach past
            the end of the slice into its dim, as the 32 columns of the block for
            ``x[tile, :17]`` do."""
            assert state.fx_node is not None
            if not for_store and not _reads_masked_lanes(state.fx_node):
                return False
            env = CompileEnvironment.current()
            extent = compute_slice_size(k, size)
            if env.is_singleton_size(extent):
                return False
            k = normalize_slice(k, size)
            start = _to_sympy(0 if k.start is None else k.start)
            config = state.device_function.config
            chunk = env.config_spec.reduction_loops.config_get(
                config.reduction_loops,
                env.allocate_reduction_dimension(extent).block_id,
                None,
            )

            def fits(end: sympy.Basic) -> bool:
                # ``32:48`` of a dynamic dim ends at Max(32, Min(48, size)).
                if isinstance(end, (Min, Max)):
                    return all(map(fits, end.args))
                if end == env.specialize_expr(_to_sympy(size)):
                    return True
                length = env.config_value(sympy.Add(end, -start), config)
                if length is None:
                    return False
                # The block is a chunk of the loop over the slice, or its length
                # rounded up to a power of two, by each call for a dynamic dim.
                return length % chunk == 0 if chunk else length.bit_count() < 2

            # An empty slice has a block of one lane.
            return env.known_equal(extent, 0) or not fits(
                env.specialize_expr(_to_sympy(size if k.stop is None else k.stop))
            )

        # Triton's block_ptr (make_block_ptr) only supports 32-bit offsets.
        # Tensor descriptors use independent multidimensional coordinates, so
        # a large total tensor numel does not impose this linear-offset limit.
        env = CompileEnvironment.current()
        if env.index_dtype == torch.int64 and not allow_descriptor_coordinates:
            return False
        group = env.tensor_indexer_broadcast_group(index)
        if group is not None and any(
            len(sources) > 1
            for sources in env.tensor_indexer_broadcast_sources(group[1])
        ):
            # Paired coordinates share an output lane; a block would load their Cartesian product.
            return False
        input_sizes = collections.deque(fake_tensor.size())
        for position, k in enumerate(index):
            input_size = 1 if k is None else input_sizes.popleft()
            # Check for tile+offset tensor first before other checks
            if (
                tile_info := _get_tile_with_offset_info(k, state.fx_node, position)
            ) is not None:
                # Tensor marked as tile.index + offset - treat like TileWithOffset
                block_index = _resolve_codegen_block_id(state, tile_info.block_id)
                try:
                    state.codegen.offset_var(block_index)
                except NotImplementedError:
                    return False
                if tile_overruns_loop(block_index, input_size):
                    return False
            elif isinstance(k, torch.SymInt):
                if (origin := _block_size_origin(k)) is not None:
                    block_index = _resolve_codegen_block_id(state, origin.block_id)
                    try:
                        state.codegen.offset_var(block_index)
                    except NotImplementedError:
                        return False
                    if tile_overruns_loop(block_index, input_size):
                        # TODO(jansel): a load could lower to block_ptr+tl.where
                        # see test/test_loops.py::TestLoops::test_data_dependent_bounds2
                        return False
            elif isinstance(k, slice):
                if slice_overruns(k, input_size):
                    return False
            elif isinstance(k, torch.Tensor):
                # A device-produced scalar is a uniform base offset for the
                # rectangular block, not advanced/vector indexing.  This is
                # useful for routed weights and batched tensor descriptors.
                scalar = _is_scalar_integer_tensor_index(k)
                info = (
                    _contiguous_integer_tensor_index_at(state, k, position)
                    if allow_descriptor_coordinates
                    else None
                )
                # TMA fills lanes past the tensor's end with zeros: a load
                # whose masked lanes must read 0 (a reduction or dot operand)
                # keeps that value there. Lanes that the pointer path masks
                # inside the tensor are for the access to turn down
                # (``masks_contiguous_index_lanes``).
                contiguous = (
                    info is not None
                    and _contiguous_integer_tensor_index_base(state, info) is not None
                )
                if (
                    not ((allow_descriptor_coordinates and scalar) or contiguous)
                    or _subscript_index_ast(state, position) is None
                ):
                    return False
        output_shape = SubscriptIndexing.compute_shape(fake_tensor, index, state)
        return len(output_shape) != 0

    def validate(self) -> None:
        n = self.ndim
        assert len(self.offsets) == n, (
            f"invalid indexing expected {n} dims, got {len(self.offsets)}"
        )
        assert len(self.block_shape) == n, (
            f"invalid indexing expected {n} dims, got {len(self.block_shape)}"
        )

    @staticmethod
    def create(
        state: CodegenState,
        fake_value: torch.Tensor,
        index: list[object],
        *,
        for_store: bool = False,
        for_descriptor: bool = False,
        prove_origins: bool = False,
    ) -> BlockedSubscriptIndexing:
        """``prove_origins`` records ``proven_descriptor_axes`` for a block
        pointer too, as a descriptor does (``for_descriptor``)."""
        res = BlockedSubscriptIndexing(
            fake_value,
            reshaped_size=SubscriptIndexing.compute_shape(fake_value, index, state),
        )
        env = CompileEnvironment.current()
        records_axes = for_descriptor or prove_origins

        def note_wide(block: int) -> None:
            # The loop that binds the block now: roots sharing a registered
            # block size are separate strategies.
            loops = state.codegen.active_device_loops.get(block)
            if prove_origins and loops and block in loops[-1].strategy.wide_root_blocks:
                res.wide_axes.add(len(res.offsets))

        def is_wide(block_size: int | torch.SymInt, block_id: int) -> bool:
            if env.known_equal(block_size, 1):
                return False
            config_size = env.block_sizes[env.canonical_block_id(block_id)].from_config(
                state.device_function.config
            )
            return not (isinstance(config_size, int) and config_size == 1)

        def is_size_one(
            size: int | torch.SymInt, block_id: int, offset: int | torch.SymInt = 0
        ) -> bool:
            # Like ``SubscriptIndexing.compute_per_dim_indexing``: a load
            # settles whether a dim a tile indexes broadcasts, and a store
            # target's dynamic dims, which the block's boundary check bounds,
            # are not compared with 1.
            if not for_store:
                env.resolve_broadcast_dim(size, block_id, offset)
            return env.known_equal(size, 1)

        def record_literal(start: int | torch.SymInt) -> None:
            if not records_axes:
                return
            dim = len(res.offsets)
            # Descriptor selection excludes empty dimensions, so zero always
            # overlaps the box, including an entire slice or a broadcast axis.
            origin = _to_sympy(start)
            if env.known_multiple(origin, 16 // fake_value.element_size()):
                res.aligned_descriptor_axes.add(dim)
            if origin == 0 or (
                env.known_nonnegative(origin)
                and env.known_nonnegative(
                    sympy.Add(
                        _to_sympy(fake_value.size(dim)), sympy.Mul(-1, origin), -1
                    )
                )
            ):
                res.proven_descriptor_axes.add(dim)

        def record_matched_tile(block: int, offset: int | torch.SymInt = 0) -> None:
            if not records_axes:
                return
            loops = state.codegen.active_device_loops.get(block)
            if not loops:
                return
            info = loops[-1].block_id_to_info.get(block)
            dim = len(res.offsets)
            width = env.block_sizes[block].from_config(state.device_function.config)
            part = _resolve_configured_extent(offset, state.device_function.config)
            align = 16 // fake_value.element_size()
            if (
                info is not None
                and info.begin_expr is not None
                and isinstance(width, int)
                and width % align == 0
                and env.known_multiple(
                    sympy.Add(
                        info.begin_expr, part if part is not None else _to_sympy(offset)
                    ),
                    align,
                )
            ):
                res.aligned_descriptor_axes.add(dim)
            if info is None or info.begin_expr is None:
                return
            size = fake_value.size(dim)
            if not (info.begin_expr == 0 and info.is_end_matching_keyed(size)):
                # A loop of whole tiles may cover only a subrange of this axis.
                # Use the absolute stop and compile-time facts, never size hints.
                end = (
                    info.grid_end_expr
                    if info.grid_end_expr is not None
                    else info.end_expr
                )
                if end is None or state.codegen.mask_var(block) is not None:
                    return
                bounds = [
                    env.specialize_expr(v)
                    for v in (info.begin_expr, end, _to_sympy(size))
                ]
                if not all(isinstance(v, sympy.Integer) for v in bounds):
                    return
                first, stop, limit = map(int, bounds)
                if not 0 <= first < stop <= limit:
                    return
            # A whole tile's subtile origins also stay in this dimension.
            if env.known_equal(offset, 0):
                res.proven_descriptor_axes.add(dim)
            elif state.codegen.mask_var(block) is None:
                if (
                    isinstance(part, int)
                    and isinstance(width, int)
                    and 0 <= part < width
                ):
                    res.proven_descriptor_axes.add(dim)

        for n, k in enumerate(index):
            if k is None:
                pass  # handled by reshaped_size
            elif isinstance(k, int):
                if k < 0:
                    k += fake_value.size(len(res.offsets))
                record_literal(k)
                res.offsets.append(state.device_function.literal_expr(k))
                res.block_shape.append(1)
            elif (
                tile_info := _get_tile_with_offset_info(k, state.fx_node, n)
            ) is not None:
                # Tensor marked as tile.index + offset
                block_id = _resolve_codegen_block_id(state, tile_info.block_id)
                if not is_size_one(
                    fake_value.size(len(res.offsets)), block_id, tile_info.offset
                ):
                    record_matched_tile(block_id, tile_info.offset)
                    note_wide(block_id)
                    offset_var = state.codegen.offset_var(block_id)
                    offset_expr = state.device_function.literal_expr(tile_info.offset)
                    res.offsets.append(f"({offset_var} + {offset_expr})")
                    res.block_shape.append(tile_info.resolved_block_size_var(env))
                else:
                    block_size = tile_info.resolved_block_size_var(env)
                    if is_wide(block_size, block_id):
                        res.broadcasts_tile = True
                        res.broadcast_dims.append(
                            (len(res.block_shape), block_size, block_id)
                        )
                    record_literal(0)
                    res.offsets.append("0")
                    res.block_shape.append(1)
            elif isinstance(k, torch.SymInt):
                if (origin := _block_size_origin(k)) is not None:
                    block_id = _resolve_codegen_block_id(state, origin.block_id)
                    if not is_size_one(fake_value.size(len(res.offsets)), block_id):
                        record_matched_tile(block_id)
                        note_wide(block_id)
                        res.offsets.append(state.codegen.offset_var(block_id))
                        res.block_shape.append(k)
                    else:
                        if is_wide(k, block_id):
                            res.broadcasts_tile = True
                            res.broadcast_dims.append(
                                (len(res.block_shape), k, block_id)
                            )
                        record_literal(0)
                        res.offsets.append("0")
                        res.block_shape.append(1)
                else:
                    # A bare hl.grid or tile.begin is the defining loop's
                    # origin. Its arithmetic and scalar tensor indices are not.
                    symbol = _symint_expr(k)
                    if records_axes and isinstance(symbol, sympy.Symbol):
                        source = HostFunction.current().expr_to_origin.get(symbol)
                        origin = source.origin if source is not None else None
                        if type(origin) is GridOrigin or isinstance(
                            origin, TileBeginOrigin
                        ):
                            record_matched_tile(
                                _resolve_codegen_block_id(state, origin.block_id)
                            )
                    # Arithmetic on a grid index or tile.begin carries its
                    # root's width, through a temporary too.
                    if prove_origins and symbol is not None:
                        for free in symbol.free_symbols:
                            source = HostFunction.current().expr_to_origin.get(free)
                            origin = source.origin if source is not None else None
                            if type(origin) is GridOrigin or isinstance(
                                origin, TileBeginOrigin
                            ):
                                note_wide(
                                    _resolve_codegen_block_id(state, origin.block_id)
                                )
                    if (index_ast := _subscript_index_ast(state, n)) is not None:
                        offset = state.codegen.lift(
                            index_ast, dce=True, prefix="index"
                        ).id
                    else:
                        offset = state.device_function.literal_expr(k)
                    res.offsets.append(
                        scalar_index_from_the_end(
                            state, k, offset, fake_value.size(len(res.offsets))
                        )
                    )
                    res.block_shape.append(1)
            elif isinstance(k, torch.Tensor):
                index_ast = _subscript_index_ast(state, n)
                if index_ast is None:
                    raise exc.InvalidIndexingType(k)
                if _is_scalar_integer_tensor_index(k):
                    res.offsets.append(_scalar_tensor_index_expr(state, k, index_ast))
                    res.block_shape.append(1)
                elif (
                    info := _contiguous_integer_tensor_index_at(state, k, n)
                ) is not None:
                    base = _contiguous_integer_tensor_index_base(state, info)
                    if base is None:
                        raise exc.InvalidIndexingType(k)
                    if records_axes:
                        align = 16 // fake_value.element_size()
                        if all(
                            proves_multiple(state, term, align)
                            for _, term in info.base_terms
                        ):
                            res.aligned_descriptor_axes.add(len(res.offsets))
                    block_size = _resolve_configured_extent(
                        info.extent, state.device_function.config
                    )
                    if block_size is None:
                        raise exc.InvalidIndexingType(k)

                    def named(value: ast.AST) -> str:
                        if isinstance(value, ast.Constant):
                            number = cast("int", value.value)
                            if number == wrapped_integer(number, torch.int32):
                                return state.device_function.literal_expr(number)
                            # Triton refuses such a number beside an int32 value, as a
                            # bound or a dynamic size is.
                            value = cast_ast(value, torch.int64)
                        return state.codegen.lift(value, dce=True, prefix="index").id

                    if ahead := _lanes_ahead_of_a_wrap(state, info, block_size):
                        res.lanes_ahead_of_wrap[len(res.offsets)] = named(ahead)
                    res.offsets.append(named(base))
                    res.block_shape.append(block_size)
                else:
                    raise exc.InvalidIndexingType(k)
            elif isinstance(k, slice):
                size = fake_value.size(len(res.offsets))
                # Handle slices with steps
                if k.step is not None and k.step != 1:
                    # Slices with steps are not supported in block_ptr mode
                    raise exc.InvalidIndexingType(
                        f"Strided slices not supported in block_ptr mode: {k}"
                    )
                # Full slice or slice without step
                start = k.start if k.start is not None else 0
                start_expr = state.device_function.literal_expr(start)
                slice_size = compute_slice_size(k, size)
                if not env.is_singleton_size(slice_size):
                    rdim = env.allocate_reduction_dimension(slice_size)
                    if _has_active_codegen_block(state, rdim.block_id):
                        offset_var = state.codegen.offset_var(rdim.block_id)
                        if offset_var == "0":
                            record_literal(start)
                        else:
                            record_matched_tile(rdim.block_id, start)
                        res.offsets.append(f"({start_expr} + {offset_var})")
                    else:
                        record_literal(start)
                        res.offsets.append(start_expr)
                    res.block_shape.append(rdim.var)
                else:
                    record_literal(start)
                    res.offsets.append(start_expr)
                    res.block_shape.append(1)
            else:
                raise exc.InvalidIndexingType(k)
        res.validate()
        return res
