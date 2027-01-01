"""The ``extra_mask`` of a ``torch.topk`` store with a flag per stored column.

A store's mask is held by the threads that own the addressed lanes: its dims
are bound to the blocks the subscript addresses
(``check_memory_mask_rebound``), so a thread tests the flag of the element it
stores.  Output ``j`` of a top-k is held instead on the lane at position ``j``
of the sorted input dim, and the store is addressed by that lane
(``_cute_topk_store_index_exprs``).  The threads that store column ``j`` hold
between them every flag of the row; without a guard each stores the column
under its own, and one set flag stores the whole row.
``cute_topk_store_mask_lane`` leaves the store to the thread that holds the
column's flag.  Where it cannot name that thread, it refuses a store whose
flags are known to vary along the row and leaves any other store as it was.

The one output of a top-1 goes into every column that its store names
(``top_1s_fill_their_columns``).  Where the store repeats it along the row
(``out[tile, :] = value``), every lane holds it (``every_lane_holds_a_top_1``)
and stores its own column, under that column's flag.
"""

from __future__ import annotations

import itertools
import math
import operator
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import TypeGuard
from typing import cast

import torch
from torch._subclasses.fake_tensor import unset_fake_temporarily

from ... import exc
from ...language._tracing_ops import _constant_tensor
from ...language.creation_ops import full as full_op
from ...language.memory_ops import is_tile_index_load
from ...language.memory_ops import load as load_op
from ...language.view_ops import subscript as subscript_op
from ..compile_environment import CompileEnvironment
from ..indexing_strategy import LANE_PRESERVING_OPS
from ..indexing_strategy import REPLACED_TILE_INDEX_META
from ..indexing_strategy import SubscriptIndexing
from ..indexing_strategy import is_block_size_index
from ..loop_dependency_checker import accesses_apart
from ..loop_dependency_checker import graph_accesses
from ..loop_dependency_checker import graphs_within
from ..loop_dependency_checker import target_tensor
from ..runtime_tensor_guards import storage_query
from ..runtime_tensor_guards import tensors_have_proven_disjoint_storage
from .cute_fx_walk import _resolve_for_loop_getitem
from .cute_fx_walk import build_inner_outputs_index
from .cute_reshape import _resolve_dim_block_id
from .cute_reshape import _subscript_slot_dims
from .emitters.memory_access import _cute_active_index_var
from .scan_ops import counts_from_the_end
from .scan_ops import cute_serial_axis
from .scan_ops import stores_of_the_result
from .state import cute_codegen_state
from .state import cute_env_state
from .view_ops import calls_are_checked
from .view_ops import no_call_is_asked

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST
    from ..inductor_lowering import CodegenState
    from ..loop_dependency_checker import _Access

_STORE_WHOLE = (
    "store the output whole and select from the stored row in a following statement"
)
# Tensors of one fill value: ``hl.full`` and ``hl.zeros``; ``torch.full``,
# ``ones`` and ``zeros`` and their ``_like`` forms.
_ONE_VALUE = (full_op, torch.ops.aten.full.default)
# A mask of these is set only where every operand is, and where any is.
_EVERY_OPERAND = (
    torch.ops.aten.bitwise_and.Tensor,
    torch.ops.aten.logical_and.default,
)
_ANY_OPERAND = (
    torch.ops.aten.bitwise_or.Tensor,
    torch.ops.aten.logical_or.default,
)
# Statements that arrange the elements of their first operand by sizes: a
# size says nothing of an element.
_ARRANGED_BY_SIZES = (
    torch.ops.aten.expand.default,
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten.repeat.default,
)
# Statements that only arrange the elements of their first operand.
_ARRANGES = (*_ARRANGED_BY_SIZES, torch.ops.aten.unsqueeze.default, subscript_op)
_PRODUCTS = (torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar)
# What ``_Constants`` knows of a statement that is no constant of the
# compilation: it has data in it, or it has none and no value either.
_NO_CONSTANT = object()
_UNCOMPUTED = object()
# The largest result, in elements, that a statement is called for.
_LARGEST_CONSTANT = 1 << 16


class _Uncomputed(Exception):
    """An expression with no data in it (``hl.arange``, numbers, fills) and
    an operation that cannot be called while the kernel is compiled."""


# Views that leave the last dim of a value in its place, unless they give it
# a last dim of 1.
_SAME_COLUMN = (
    subscript_op,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.expand.default,
)


class _FlagSources(NamedTuple):
    """What the flags of an ``extra_mask`` vary with along its last dim."""

    # The lengths of the ``hl.arange`` along the dim that flags are computed
    # from: a flag of its column's index is the same on every thread that
    # indexes the row there, a row's own or not.  And those of the index
    # tensors along the dim that flags are loaded through.
    ranges: tuple[int | torch.SymInt, ...]
    # Elements loaded along the dim: held by the threads of the row they are
    # read through.
    loaded: bool
    # A statement the walk does not place: its flags may vary along the dim
    # or be one for the row.
    unplaced: bool
    # The lengths of the ``hl.arange`` in constants that have one value in
    # every column of the range, other than "set": no flag varies with
    # them, but a lane past the range's columns computes another value, so
    # the guard takes them as it takes a range and no refusal does.
    constants: tuple[int | torch.SymInt, ...]

    @property
    def known_to_vary(self) -> bool:
        """Flags that are taken to differ between the columns of a row.  A
        range does unless its expression has a value that says otherwise: in
        one statement with data it has none (``hl.arange(4)[None, :] <
        lengths[tile, 0:1]``), and is taken to vary there too."""
        return bool(self.ranges) or self.loaded


def _flag_sources(
    state: CodegenState, mask: object, constants: _Constants
) -> _FlagSources:
    """Follow a mask back to what its flags vary with along its last dim.

    The walk goes through the statements that leave the last dim in its
    place and compute a flag from their operands at the same column:
    elementwise operations (ATen's ``pointwise`` tag; a lowering that is
    pointwise in Inductor's sense may still compute from the index, as
    ``torch.tril`` does), ``hl.subscript``, ``unsqueeze`` and ``expand``, a
    view, copy or alias in the shape of its input (``LANE_PRESERVING_OPS``),
    and from a value that a device loop hands out into the loop's body (the
    trip loop of a rolled row computes the row's values).  It ends at

    - a value without the dim (a number, a 0-d tensor, a last dim of 1),
      also one repeated along it: one element for the row, which every lane
      reads;
    - a tensor of one fill value (``_ONE_VALUE``): every element is that
      value;
    - an expression of ``hl.arange`` and numbers alone that is set in every
      column by its value (``_one_value_along_the_row``), or an ``|`` with
      one;
    - such an expression with another one value for the row, or an ``&``
      with one that is set in no column (``_FlagSources.constants``);
    - an ``hl.arange`` along the dim, a load along the dim, or a statement
      of another kind (``_FlagSources``).  A statement of another kind is
      followed to what it is computed from, one with several outputs
      (``torch.sort``) too: its flags are known to vary where a load is
      below it;
    - an expression of ``hl.arange`` and numbers alone that has no value
      here (``_Uncomputed``: a scan of a range).  Nothing below it is data,
      and it may be one value along the row or not: it counts as a statement
      of another kind and is not followed.

    A mask that ends only in the first three has one flag per row
    (``(flags[tile, 0:1] > 0).expand(-1, 4)``, ``hl.full([tile, 4], True)``,
    ``hl.arange(4)[None, :] // 5 == 0``).

    An ``hl.arange`` along the dim is taken to vary unless its expression
    has a value that says otherwise.  Sizes do not take the value away: a
    range spread to the tile's rows by an ``expand`` or a view is a
    constant still (``_arranged``).  Data in the same statement do:
    ``hl.arange(4)[None, :] < lengths[tile, 0:1]`` keeps a count of columns
    per row, and ``hl.arange(4)[None, :] + tile.index[:, None] >= 0``,
    which is set in every column by what an index can be, is taken to vary
    with it.
    """
    if not isinstance(mask, torch.fx.Node):
        return _FlagSources((), False, True, ())
    env = CompileEnvironment.current()

    def without_the_dim(value: object) -> bool:
        if isinstance(value, (list, tuple)):
            # A statement with several outputs (``torch.sort``): one output
            # with the dim, and what is below the statement is followed.
            return all(map(without_the_dim, value))
        return (
            not isinstance(value, torch.Tensor)
            or value.ndim == 0
            or env.known_equal(value.shape[-1], 1)
        )

    def in_the_shape_of_its_input(node: torch.fx.Node) -> bool:
        value = node.meta.get("val")
        source = node.args[0]
        source_value = (
            source.meta.get("val") if isinstance(source, torch.fx.Node) else None
        )
        # ``known_equal``: comparing the symbolic sizes would add guards.
        return (
            isinstance(value, torch.Tensor)
            and isinstance(source_value, torch.Tensor)
            and value.ndim == source_value.ndim
            and all(map(env.known_equal, value.shape, source_value.shape))
        )

    loop_outputs = build_inner_outputs_index(state)
    ranges: list[int | torch.SymInt] = []
    one_valued: list[int | torch.SymInt] = []
    loaded = unplaced = False
    pending = [mask]
    seen: set[torch.fx.Node] = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if without_the_dim(node.meta.get("val")) or node.target in _ONE_VALUE:
            continue
        repeated = (
            node.args[0] if node.target is torch.ops.aten.repeat.default else None
        )
        if isinstance(repeated, torch.fx.Node) and without_the_dim(
            repeated.meta.get("val")
        ):
            continue
        computed_in_a_loop = _resolve_for_loop_getitem(node, loop_outputs)
        if computed_in_a_loop is not None:
            pending.append(computed_in_a_loop)
            continue
        try:
            one_value = _one_value_along_the_row(constants, node)
        except _Uncomputed:
            # Ranges and numbers alone, so no load is below it, and no value
            # for it here: its flags may vary or be one for the row.
            unplaced = True
            continue
        if one_value is not None:
            if not one_value:
                one_valued += _range_lengths(node)
            continue
        if node.target is torch.ops.prims.iota.default:
            ranges.append(node.meta["val"].shape[-1])
        elif node.target is load_op:
            loaded = True
            # Elements loaded through an index tensor (an ``hl.arange``) sit
            # on that index's lanes, found by its length as a range's are.
            index = node.args[1]
            last = index[-1] if isinstance(index, (list, tuple)) and index else None
            through = last.meta.get("val") if isinstance(last, torch.fx.Node) else None
            if isinstance(through, torch.Tensor) and through.ndim > 0:
                ranges.append(through.shape[-1])
        elif (
            in_the_shape_of_its_input(node)
            if node.target in LANE_PRESERVING_OPS
            else node.target in _SAME_COLUMN
            or torch.Tag.pointwise in getattr(node.target, "tags", ())
        ):
            pending.extend(node.all_input_nodes)
        else:
            # Not placed: the statement may make flags that vary of ones that
            # do not (a scan of a fill).  What it is computed from still says
            # whether they are known to: a load below it.  (With nothing
            # below it that is data, it had no value above.)
            unplaced = True
            pending.extend(node.all_input_nodes)
    return _FlagSources(tuple(ranges), loaded, unplaced, tuple(one_valued))


def _range_lengths(expression: torch.fx.Node) -> list[int | torch.SymInt]:
    """The lengths of the ``hl.arange`` that ``expression`` is computed
    from."""
    lengths: list[int | torch.SymInt] = []
    pending = [expression]
    seen: set[torch.fx.Node] = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.target is torch.ops.prims.iota.default:
            lengths.append(node.meta["val"].shape[-1])
        pending.extend(node.all_input_nodes)
    return lengths


def _one_value_along_the_row(
    constants: _Constants, factor: torch.fx.Node
) -> bool | None:
    """Whether ``factor`` is the same in every column of its ranges by its
    value: True where that value is "set", False for any other, None where
    the columns differ or the value is not known.

    It is known for an expression of ``hl.arange`` and numbers alone
    (``_range_factor``: ``hl.arange(4)[None, :] >= 0`` is set in every
    column), for an ``&`` with such an expression that is set in no column
    and for an ``|`` with one that is set in every column, whatever the
    other operand is.  Raises ``_Uncomputed`` for an expression of ranges
    and numbers alone that has no value here: nothing below it is data."""
    known = _range_factor(constants, factor)
    # The values are numbers of this compilation, not of the trace.
    with unset_fake_temporarily():
        if known is not None:
            if known.ndim == 0 or not bool((known == known[..., :1]).all()):
                return None
            return known.dtype == torch.bool and bool(known.all())
        if factor.target not in _EVERY_OPERAND + _ANY_OPERAND:
            return None
        decides = factor.target in _ANY_OPERAND
        for operand in factor.args:
            try:
                known = _range_factor(constants, operand)
            except _Uncomputed:
                continue
            if (
                known is not None
                and known.dtype == torch.bool
                and bool((known == decides).all())
            ):
                return decides
        return None


class _Row(NamedTuple):
    """A constant whose elements along its last dim are computed and whose
    dims before it are not: a fill of a shape that is no literal (a tile's),
    as a tensor of its one element, and what elementwise statements make of
    one.  Each row of the value is a row of ``elements``, or its one
    element.  ``elements`` has a dim, as the value has: a tensor without one
    takes part in type promotion by other rules (an int64 element beside an
    int32 range would leave the result int32)."""

    elements: torch.Tensor


def _tensors_in(value: object) -> list[torch.Tensor]:
    if isinstance(value, _Row):
        return [value.elements]
    if isinstance(value, (list, tuple)):
        return [tensor for item in value for tensor in _tensors_in(item)]
    return [value] if isinstance(value, torch.Tensor) else []


def _rows_as_elements(value: object) -> object:
    """``value`` with each ``_Row`` in it as its elements."""
    if isinstance(value, _Row):
        return value.elements
    if isinstance(value, (list, tuple)):
        return type(value)(_rows_as_elements(item) for item in value)
    return value


class _Constants:
    """The values that the statements above one mask have while the kernel
    is compiled, each computed once.

    A number or another plain object is its own value, an ``hl.arange`` of
    a literal length its elements, a tensor that the kernel makes of
    literals its elements too (``torch.tensor(0)``, a fill of a literal
    value: ``_ONE_VALUE``), a statement of such arguments what calling it
    returns.  A fill whose shape is no literal has its value all the same
    (``_Row``), which an elementwise statement can read.  So has a constant
    that a statement arranges by sizes that are no literals: the sizes of
    ``hl.arange(4)[None, :].expand(tile_size, 4)`` say nothing of an
    element, and the result has the operand's rows (``_arranged``).
    Anything else with data in it is ``_NO_CONSTANT``: a load, a host
    tensor, a size of a tensor, and a statement with such an argument,
    whatever its other arguments are, but for an integer product with the
    number 0 (``_of_data``).  So is an ``hl.arange`` whose length is no
    literal or past ``_LARGEST_CONSTANT``, which stays a range to the walk.
    A statement of constants that cannot be called here has no value
    (``_Uncomputed``): one that is no ATen overload (a scan), an in-place
    one, one that raises, one whose result is larger than
    ``_LARGEST_CONSTANT`` elements, one that reads a ``_Row`` and neither
    is elementwise nor keeps its rows.
    """

    def __init__(self) -> None:
        self._values: dict[torch.fx.Node, object] = {}

    def of(self, argument: object) -> object:
        """``argument`` of a statement as a constant, or ``_NO_CONSTANT``.
        Raises ``_Uncomputed`` for an expression of ranges and numbers
        alone with a statement that has no value."""
        # Bottom up, without recursion over the statements and each once: a
        # chain may be longer than the interpreter's stack, and an operand
        # read twice at every step would be computed 2**steps times.
        pending = [node for node in _nodes_in(argument) if node not in self._values]
        while pending:
            node = pending[-1]
            if node in self._values:
                pending.pop()
                continue
            # A fill's shape says nothing of its elements, nor do the sizes
            # that a statement arranges its operand by: only the fill's
            # value and that operand are operands.
            operands = (
                _nodes_in(node.args[1:2])
                if node.target in _ONE_VALUE
                else _nodes_in(node.args[:1])
                if node.target in _ARRANGED_BY_SIZES
                else node.all_input_nodes
            )
            if any(self._values.get(operand) is _NO_CONSTANT for operand in operands):
                # Data: whatever the other operands are, computed or not.
                self._values[node] = _of_data(node)
            elif unknown := [o for o in operands if o not in self._values]:
                pending.append(unknown[0])
                continue
            elif any(self._values[operand] is _UNCOMPUTED for operand in operands):
                self._values[node] = _UNCOMPUTED
            else:
                self._values[node] = self._call(node)
            pending.pop()
        value = self._value(argument)
        if value is _UNCOMPUTED:
            raise _Uncomputed
        return value

    def _value(self, argument: object) -> object:
        """``argument`` with the values of its statements, all known."""
        if isinstance(argument, (list, tuple)):
            items = [self._value(item) for item in argument]
            for verdict in (_NO_CONSTANT, _UNCOMPUTED):
                if any(item is verdict for item in items):
                    return verdict
            return type(argument)(items)
        if isinstance(argument, slice):
            bounds = self._value((argument.start, argument.stop, argument.step))
            return slice(*bounds) if isinstance(bounds, tuple) else bounds
        if isinstance(argument, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return _NO_CONSTANT
        if isinstance(argument, torch.fx.Node):
            return self._values[argument]
        return argument

    def _call(self, node: torch.fx.Node) -> object:
        """The value of a statement whose operands are constants."""
        if node.op != "call_function":
            return _NO_CONSTANT
        statement = node.target
        fill = statement in _ONE_VALUE
        # Sizes that are no literals (a tile's) are not read: the statement
        # is not called with them.
        by_sizes = statement in _ARRANGED_BY_SIZES and not _is_literal(node.args[1:])
        arguments = self._value(
            node.args[1:2] if fill else node.args[:1] if by_sizes else node.args
        )
        keywords = {name: self._value(value) for name, value in node.kwargs.items()}
        if not isinstance(arguments, tuple) or any(
            value is _NO_CONSTANT for value in keywords.values()
        ):
            return _NO_CONSTANT
        if statement is torch.ops.prims.iota.default:
            length = arguments[0] if arguments else None
            start = keywords.get("start", 0)
            step = keywords.get("step", 1)
            dtype = keywords.get("dtype")
            if not (
                isinstance(length, int)
                and isinstance(start, int)
                and isinstance(step, int)
                and isinstance(dtype, torch.dtype)
                and 0 <= length <= _LARGEST_CONSTANT
            ):
                # A range all the same, which the walk records as one.
                return _NO_CONSTANT
            # The values are numbers of this compilation, not of the trace.
            with unset_fake_temporarily():
                return start + step * torch.arange(length, dtype=dtype)
        if not (fill or statement is _constant_tensor or _tensors_in(arguments)):
            # A statement of numbers alone that names its tensor (a host
            # tensor, the source of a symbol) or draws it: data.
            return _NO_CONSTANT
        if "device" in keywords:
            # Computed here, wherever the kernel keeps it.
            keywords["device"] = None
        with unset_fake_temporarily():
            try:
                if fill:
                    return _fill(node, arguments[0], keywords)
                if statement in _ARRANGES and (
                    by_sizes or isinstance(arguments[0], _Row)
                ):
                    return _arranged(node, arguments[0])
                if any(isinstance(v, _Row) for v in (*arguments, *keywords.values())):
                    return _of_rows(statement, arguments, keywords)
                return _called(node, arguments, keywords)
            except (
                RuntimeError,
                TypeError,
                ValueError,
                IndexError,
                ArithmeticError,
            ):
                return _UNCOMPUTED


def _of_data(node: torch.fx.Node) -> object:
    """What a statement with data in an operand is: no constant, but for an
    integer product with the number 0, which is 0 whatever the data are
    (``tile.index[:, None] * 0``: zeros in the tile's rows, as a fill of
    its shape is).  A float's product is not: ``nan * 0`` is no 0."""
    value = node.meta.get("val")
    if (
        node.target in _PRODUCTS
        and any(isinstance(factor, int) and factor == 0 for factor in node.args)
        and isinstance(value, torch.Tensor)
        and value.ndim > 0
        and not (value.dtype.is_floating_point or value.dtype.is_complex)
    ):
        # The value is a number of this compilation, not of the trace.
        with unset_fake_temporarily():
            return _Row(torch.zeros(1, dtype=value.dtype))
    return _NO_CONSTANT


def _fill(node: torch.fx.Node, number: object, keywords: dict[str, object]) -> object:
    """A fill by its value: ``hl.full(shape, value, dtype, device)`` or
    ATen's, which has its dtype by keyword.  Its shape says nothing of its
    elements: where that is no literal (a tile's), the fill is its one
    element (``_Row``)."""
    shape = node.args[0]
    dtype = node.args[2] if node.target is full_op else keywords.get("dtype")
    if not isinstance(number, (bool, int, float)) or not isinstance(
        dtype, (torch.dtype, type(None))
    ):
        return _UNCOMPUTED
    sizes = (
        [size for size in shape if isinstance(size, int)]
        if isinstance(shape, (list, tuple))
        else []
    )
    if not isinstance(shape, (list, tuple)) or len(sizes) != len(shape):
        return _Row(torch.full((1,), number, dtype=dtype))
    if math.prod(sizes) > _LARGEST_CONSTANT:
        return _UNCOMPUTED
    return torch.full(sizes, number, dtype=dtype)


def _of_rows(
    statement: object, arguments: tuple[object, ...], keywords: dict[str, object]
) -> object:
    """What a statement makes of operands that are ``_Row``: rows again
    where it computes each element from its operands' elements at that
    place and returns a new tensor (ATen's ``pointwise`` tag: arithmetic,
    comparisons, ``torch.where`` on tensors, clamps), and nothing known
    otherwise (a cast, a view, a reduction, a scan)."""
    if not _can_be_called(statement) or torch.Tag.pointwise not in statement.tags:
        return _UNCOMPUTED
    arguments = cast("tuple[object, ...]", _rows_as_elements(arguments))
    keywords = {name: _rows_as_elements(value) for name, value in keywords.items()}
    shapes = [tensor.shape for tensor in _tensors_in([arguments, [*keywords.values()]])]
    if math.prod(torch.broadcast_shapes(*shapes)) > _LARGEST_CONSTANT:
        return _UNCOMPUTED
    result = statement(*arguments, **keywords)
    return _Row(result) if isinstance(result, torch.Tensor) else _UNCOMPUTED


def _arranged(node: torch.fx.Node, source: object) -> object:
    """What a statement that only arranges its operand's elements
    (``_ARRANGES``) makes of a constant, where a shape is no literal: the
    statement's sizes (``flags.expand(tile.size, 4)``), or the operand's (a
    ``_Row``).  It is the operand's rows again (``_Row``) where each row of
    the result is a row of the operand, at a place that an elementwise
    statement pairs as it pairs the rows themselves:

    - an ``expand``, which repeats rows in new leading dims, or spreads a
      row's one element along it;
    - a constant of one element, however it is arranged;
    - a constant of one row under a view, a ``repeat``, an ``unsqueeze`` or
      a subscript of full slices and new dims that leaves the last dim as
      long as it was, by the shapes that the trace recorded.

    Any other arrangement has no value: a view that cuts the rows anew, a
    ``repeat`` along the row, a subscript that selects columns, several
    rows that a view lays out anew, a result without a dim."""
    elements = source.elements if isinstance(source, _Row) else source
    result = node.meta.get("val")
    if not (
        isinstance(elements, torch.Tensor)
        and isinstance(result, torch.Tensor)
        and result.ndim > 0
    ):
        return _UNCOMPUTED
    if elements.ndim == 0:
        elements = elements.reshape(1)
    statement = node.target
    if statement is torch.ops.aten.expand.default or elements.numel() == 1:
        return _Row(elements)
    if elements.numel() != elements.shape[-1]:
        # Several rows: which of them a row of the result is depends on the
        # sizes.
        return _UNCOMPUTED
    if statement is subscript_op:
        index = node.args[1]
        if not isinstance(index, (list, tuple)) or not all(
            entry is None or entry == slice(None) for entry in index
        ):
            return _UNCOMPUTED
    first = node.args[0]
    operand = first.meta.get("val") if isinstance(first, torch.fx.Node) else None
    if (
        isinstance(operand, torch.Tensor)
        and operand.ndim > 0
        # ``known_equal``: comparing the symbolic sizes would add guards.
        and CompileEnvironment.current().known_equal(
            result.shape[-1], operand.shape[-1]
        )
    ):
        return _Row(elements)
    return _UNCOMPUTED


def _is_literal(argument: object) -> bool:
    """Whether ``argument`` is integers alone, as sizes of a literal shape
    are."""
    if isinstance(argument, (list, tuple)):
        return all(map(_is_literal, argument))
    return isinstance(argument, int)


def _called(
    node: torch.fx.Node, arguments: tuple[object, ...], keywords: dict[str, object]
) -> object:
    """What a statement of constants returns, where it can be called and its
    result is no larger than ``_LARGEST_CONSTANT`` elements."""
    statement = node.target
    if statement is _constant_tensor:
        # ``torch.tensor(0)`` in a kernel.
        number, dtype = arguments
        if isinstance(number, (bool, int, float)) and isinstance(dtype, torch.dtype):
            return torch.tensor(number, dtype=dtype)
        return _UNCOMPUTED
    # By the shape that the trace recorded for the result.
    result = _tensors_in(node.meta.get("val"))
    if not result or not all(
        all(isinstance(size, int) for size in tensor.shape)
        and tensor.numel() <= _LARGEST_CONSTANT
        for tensor in result
    ):
        return _UNCOMPUTED
    if statement is subscript_op:
        source, index = arguments
        if isinstance(source, torch.Tensor) and isinstance(index, list):
            return source[tuple(index)]
    elif statement is operator.getitem:
        # An output of a statement with several (a sort).
        source, index = arguments
        if isinstance(source, (list, tuple)) and isinstance(index, int):
            return source[index]
    elif _can_be_called(statement):
        return statement(*arguments, **keywords)
    return _UNCOMPUTED


def _can_be_called(statement: object) -> TypeGuard[torch._ops.OpOverload]:
    """Whether ``statement`` is an ATen operation that computes its result
    from its arguments alone and leaves them as they are: no random draw,
    no in-place form (which would change the value kept for its operand)."""
    return (
        isinstance(statement, torch._ops.OpOverload)
        and torch.Tag.nondeterministic_seeded not in statement.tags
        and not statement._schema.is_mutable
    )


def _nodes_in(argument: object) -> list[torch.fx.Node]:
    if isinstance(argument, torch.fx.Node):
        return [argument]
    if isinstance(argument, (list, tuple)):
        return [node for item in argument for node in _nodes_in(item)]
    if isinstance(argument, slice):
        return _nodes_in((argument.start, argument.stop, argument.step))
    return []


def _range_factor(constants: _Constants, factor: object) -> torch.Tensor | None:
    """The value of a mask factor with no data in it: an expression whose
    leaves are ``hl.arange`` of literal lengths and numbers alone
    (``hl.arange(4)[None, :] // 5 == 0``).  It is a constant of the
    compilation, computed by calling its own statements on the ranges.  None
    for a factor with any other leaf.  Raises ``_Uncomputed`` for such an
    expression with a statement that cannot be called here.

    Its last dim is the factor's, or 1 where the factor is one value along
    it, and each row of the factor is a row of it: behind a fill whose shape
    is no literal the dims before the last are not computed (``_Row``).
    """
    if not isinstance(factor, torch.fx.Node):
        return None
    known = constants.of(factor)
    if isinstance(known, _Row):
        return known.elements
    return known if isinstance(known, torch.Tensor) else None


def _columns_with_a_flag(constants: _Constants, mask: object, columns: int) -> int:
    """One past the last of ``columns`` stored columns whose flag can be set.

    A mask is set only where every factor of its ``&`` is, and the factors
    computed from ``hl.arange`` and numbers alone are known here
    (``_range_factor``): under ``(hl.arange(4)[None, :] < 2) &
    (flags[tile, :] > 0)`` columns 2 and 3 are never stored, whatever is
    loaded, and need no thread that holds their flag.
    """
    last = columns
    factors = [mask]
    while factors:
        factor = factors.pop()
        if isinstance(factor, torch.fx.Node) and factor.target in _EVERY_OPERAND:
            factors.extend(factor.args)
            continue
        try:
            known = _range_factor(constants, factor)
        except _Uncomputed:
            continue
        # The values are numbers of this compilation, not of the trace.
        with unset_fake_temporarily():
            if (
                known is None
                or known.dtype != torch.bool
                or known.ndim == 0
                or known.shape[-1] != columns
            ):
                continue
            can_be_set = known.reshape(-1, columns).any(dim=0).tolist()
        last = min(
            last, max((j + 1 for j, flag in enumerate(can_be_set) if flag), default=0)
        )
    return last


def _store_is_in_the_loop_of(state: CodegenState, block_id: int) -> bool:
    """Whether the statement being generated sits in the loop or grid of
    ``block_id``.  A rolled row's statements run in its trip loop, and the
    store of a top-k output, which is no value of the flags' row, comes
    after it, in a lane loop made anew for its index
    (``_cute_rolled_replica``): the flag it would test there is the last
    trip's."""
    grid = state.codegen.current_grid_state
    return bool(state.codegen.active_device_loops.get(block_id)) or (
        grid is not None and block_id in grid.block_ids
    )


def _flags_meet_outputs(
    state: CodegenState, flag_row: int, sorted_row: int, k: int, held: bool
) -> bool:
    """Whether, for each of the first ``k`` stored columns (those whose flag
    can be set, ``_columns_with_a_flag``), a thread that has the column's
    flag also indexes ``sorted_row`` at that column.

    A thread computes the selected value at its own index of the sorted row
    by ranking the whole row itself, whichever threads that row has.  A flag
    that is ``held`` is an element of ``flag_row`` (a loaded one) and belongs
    to that row's own threads.  The launch's threads past them index the row
    from their thread index as well, past its end where it has no bounds
    mask: no held flag is taken from them, while a flag computed from its
    column's index is the same on them.  On two thread axes a flag's thread
    has a lane at every index of the sorted row, and so has a row that one
    thread walks in lanes.  On one axis, thread ``t`` of the ``T`` threads of
    ``flag_row`` has the flags ``t + lane * T`` and indexes the sorted row at
    ``t + lane * S``: the two agree at ``t`` for every thread of the launch,
    which for held flags is the columns below ``T`` and, where ``S`` divides
    ``T``, every column.  That is for rows of strided lanes.  A row with a
    vector width ``V`` gives thread ``t`` the runs of ``V`` columns that
    start at ``(chunk * T + t) * V``: there a column has its thread where
    one thread of both rows has it in a run of each.
    """
    # Not at module level: `reduction_strategy` imports `helion.language`,
    # which is still being initialized when this module is first imported.
    from ..reduction_strategy import LoopedReductionStrategy
    from ..reduction_strategy import PersistentReductionStrategy
    from ..reduction_strategy import ReductionStrategy

    if flag_row == sorted_row:
        return True
    cg = state.codegen
    layout: list[tuple[int, int, int]] = []
    for block_id in (flag_row, sorted_row):
        loops = cg.active_device_loops.get(block_id)
        owner = loops[-1] if loops else cg.current_grid_state
        if owner is None:
            return True
        axis = owner.block_thread_axes.get(block_id)
        if axis is None:
            return True
        strategy = owner.strategy
        # The thread count the row's index is spelled with.  The public
        # ``thread_block_sizes()`` is empty where the strategy's emitter does
        # not claim the axis, although the block's index reads it.
        threads = (
            strategy._reduction_thread_count()
            if isinstance(strategy, ReductionStrategy)
            else 0
        )
        vector = (
            strategy._cute_reduction_vec_width
            if isinstance(
                strategy, (PersistentReductionStrategy, LoopedReductionStrategy)
            )
            else 1
        )
        layout.append((axis, threads, vector))
    (flag_axis, flag_threads, flag_vector), layout_of_sorted = layout
    sorted_axis, sorted_threads, sorted_vector = layout_of_sorted
    if flag_axis != sorted_axis:
        return True
    if flag_vector == 1 and sorted_vector == 1:
        return not held or (
            flag_threads > 0
            and (
                k <= flag_threads
                or (sorted_threads > 0 and flag_threads % sorted_threads == 0)
            )
        )
    # In vectors: by the threads that both rows have.
    return all(
        any(
            (column // flag_vector) % flag_threads == thread
            and (column // sorted_vector) % sorted_threads == thread
            for thread in range(min(flag_threads, sorted_threads))
        )
        for column in range(k)
    )


def _dims(value: torch.Tensor, rank: int) -> list[int | torch.SymInt]:
    """The sizes of the last ``rank`` dims of ``value``, 1 for those that it has not."""
    sizes: list[int | torch.SymInt] = [*[1] * rank, *value.shape]
    return sizes[len(sizes) - rank :]


def _is_tile(size: int | torch.SymInt) -> bool:
    """Whether a dim of this size is that of a tile, and not one of the row's lanes."""
    env = CompileEnvironment.current()
    block_id = env.get_block_id(size)
    return block_id is not None and not env.block_sizes[block_id].reduction


def _repeats_along_the_lanes(store: torch.fx.Node) -> bool:
    """Whether ``store`` writes the one element of a top-1 into more than one column.
    The rows of a tile may share one, as in ``out[tile, :1] = value`` for the ``value``
    of ``z[:, :]`` with one row: one lane stores it for all of them.  Not so the tile
    that is sorted itself, ``out[tile] = torch.topk(x[tile], 1).values``."""
    # (``held_by_lanes`` imports the device IR.)
    from .held_by_lanes import repeated_sizes

    env = CompileEnvironment.current()
    topk = cast("torch.fx.Node", store.args[2])
    while topk.target is not torch.ops.aten.topk.default:
        topk = cast("torch.fx.Node", topk.args[0])
    row = cast("torch.fx.Node", topk.args[0]).meta["val"].shape[-1]
    sizes = cast("list[int | torch.SymInt]", repeated_sizes(store))
    return any(
        not _is_tile(size) or env.get_block_id(size) == env.get_block_id(row)
        for size in sizes
    )


def _names_its_column(store: torch.fx.Node) -> bool:
    """Whether the column of ``store`` may be another for each lane of a tile, as in
    ``out[tile] = value`` for the ``value`` of ``x[:]``."""
    return bool(_nodes_in(index_of_the_column(store)))


def index_of_the_column(store: torch.fx.Node) -> object:
    """The last index of ``store`` that names more than one place: ``tile`` in
    ``out[row, tile, 0]``, or None if none does."""
    env = CompileEnvironment.current()
    index = store.args[1]
    assert isinstance(index, (list, tuple))
    for entry in reversed(index):
        value = entry.meta["val"] if isinstance(entry, torch.fx.Node) else entry
        if (
            isinstance(value, slice)
            or is_block_size_index(value)
            or isinstance(value, torch.Tensor)
            # (One on no lanes, as ``hl.full([8], 0)``, is the same place for all.)
            and any(env.get_block_id(size) is not None for size in value.shape)
        ):
            return entry
    return None


def _has_an_index_on_other_lanes(store: torch.fx.Node) -> bool:
    """Whether two index tensors of ``store`` broadcast that have their elements on
    different lanes: on those of a tile and of a row, as in
    ``out[rows, order[tile], hl.arange(8)] = value``, of two tiles, or of two rows,
    as those of ``a[:]`` and ``b[:n]``, whose lengths are not known to be equal.  Eager
    mode pairs their elements, and no lane has both of a pair.

    The store may have a tile in the place of its index by now: ``out[rows, order[tile],
    other.index] = value`` (``REPLACED_TILE_INDEX_META``).  So this asks about the
    subscript that the lowering sees and about the one of the program."""
    # (``memory_ops`` imports this module.)
    from .memory_ops import _cute_constant_along

    env = CompileEnvironment.current()
    index = store.args[1]
    assert isinstance(index, (list, tuple))
    lowered = [
        entry.meta["val"] if isinstance(entry, torch.fx.Node) else entry
        for entry in index
    ]
    replaced = store.meta.get(REPLACED_TILE_INDEX_META, {})
    written = list(itertools.starmap(replaced.get, enumerate(lowered)))
    for entries in (lowered, written) if replaced else (lowered,):
        group = env.tensor_indexer_broadcast_group(entries)
        if group is None:
            continue
        first, values = group
        for sources in env.tensor_indexer_broadcast_sources(values):
            sizes = [
                values[number].size(dim)
                for number, dim in sources
                if not _cute_constant_along(index[first + number], dim)
            ]
            # (A range takes the lanes of the row that its length resolves to, else its own.)
            if len(set(map(env.resolve_block_id, sizes))) > 1:
                return True
    return False


def _lanes_have_their_own_columns(store: torch.fx.Node) -> bool:
    """Whether ``store`` leaves each lane of the row that it is stored over a column of
    its own, with that column's flag of the mask.

    Under a mask it does not with flags along another dim than the last that are not
    known to be on its lanes (``_flag_sources`` places those of the last dim only).  Those
    of an ``hl.arange`` are not: it takes the lanes of a dim that has its length in the
    config, which may be the tile."""
    target, _, _, mask = store.args
    if isinstance(target, tuple):
        return True
    env = CompileEnvironment.current()
    stored = SubscriptIndexing.node_shape(store)
    # A scalar condition (``tile.begin < 2``) is one flag for all lanes.
    if not isinstance(mask, torch.fx.Node) or not isinstance(
        flags := mask.meta["val"], torch.Tensor
    ):
        return True
    has_range = bool(_range_lengths(mask))
    return all(
        env.known_equal(size, 1)
        or _is_tile(size)
        or (not has_range and env.known_equal(size, to))
        for size, to in zip(_dims(flags, len(stored))[:-1], stored, strict=False)
    )


def _launch_accesses(
    graphs: Sequence[GraphInfo], root_id: int, tensors: dict[int, torch.Tensor]
) -> list[_Access]:
    """The accesses of all root loops that share the launch of ``root_id``, and in
    ``tensors`` a tensor of each storage.  (``tile.index[:, None]`` is a load of a tensor,
    too, but it reads no memory.  Under a mask it stays an access: it is 0 where the mask
    is not set, and ``accesses_apart`` takes a store at that place for one at the tile's
    own.)"""
    from ..device_ir import RootGraphInfo

    root = graphs[root_id]
    assert isinstance(root, RootGraphInfo)
    return [
        access
        for graph in graphs
        if isinstance(graph, RootGraphInfo) and graph.phase_index == root.phase_index
        for access in graph_accesses(graphs, graph.graph_id, tensors=tensors).accesses
        if not (
            access.node.target is load_op
            and is_tile_index_load(access.node)
            and access.node.args[2] is None
        )
    ]


def _share_no_memory(one: torch.Tensor, other: torch.Tensor) -> bool:
    """Whether two tensors have no memory in common at any call of the generated code."""
    env = CompileEnvironment.current()
    proof = None if calls_are_checked(env) else no_call_is_asked
    return tensors_have_proven_disjoint_storage(
        env, one, other, runtime_proof=proof
    ) and (
        not env.inputs_are_graph_buffers
        or env.graph_gives_own_memory(one)
        or env.graph_gives_own_memory(other)
    )


def _has_one_name_for_its_memory(
    launch: Sequence[_Access],
    tensors: Mapping[int, torch.Tensor],
    stores: Collection[torch.fx.Node],
) -> bool:
    """Whether a launch with these accesses, to the storages of ``tensors``, reaches all
    memory that it writes by one name only: any two tensors share none, or it writes
    neither.

    The passes over the lanes relate two accesses by the name of their tensor.  A top-1
    in every lane changes the order of others unseen, as its sort leaves the loop over
    the lanes.  With ``again`` for ``x``::

        again[tile, :1] = y[tile, :1]
        value, index = torch.topk(x[tile, :], 1)

    the sort reads the row ahead of the store.

    A pointer may lead to the memory of any tensor, so its accesses count too.  Those of
    ``stores``, the stores of these top-1s, do not: they have no guard for the lane that
    holds the element, so every lane has to hold it."""
    names: dict[object, torch.Tensor | None] = {}
    written: set[object] = set()
    for access in launch:
        target = None
        if access.reach == "indexed":
            target = target_tensor(access.node.args[0])
            if target is None and access.node in stores:
                continue
        name = (access.reach, access.storage) if target is None else id(target)
        names[name] = tensors.get(access.storage) if target is None else target
        if access.kind != "read":
            written.add(name)
    with storage_query(CompileEnvironment.current(), allow_unbound=False):
        return all(
            written.isdisjoint((one, other))
            or (
                (first := names[one]) is not None
                and (second := names[other]) is not None
                and _share_no_memory(first, second)
            )
            for one, other in itertools.combinations(names, 2)
        )


def _is_alone(
    store: torch.fx.Node,
    launch: Sequence[_Access],
    root: torch.fx.Graph,
    graphs: Sequence[GraphInfo],
) -> bool:
    """Whether no other access of the ``launch`` may touch what ``store``, a store of a
    top-1 in the root loop ``root``, writes.

    The lanes of a thread run one after the other.  If each of them stores the top-1, one
    may store over what the lane ahead of it has stored behind the top-1::

        out[tile, :8] = value  # lane 1 stores column 1
        out[tile, 1:] = y[tile, :]  # lane 0 has stored it

    The passes over the lanes order most of such accesses, or refuse the kernel.  They do
    not see one at a place that all lanes share under a mask of each lane, and in a
    register tile they do not refuse.  So nothing else may touch these elements."""
    own = target_tensor(store.args[0])
    return own is None or all(
        node.graph is store.graph is root
        and accesses_apart(store, node, graphs)
        # The proof takes ``tile.begin - 6`` for no column at all in the first tile.
        and not any(
            counts_from_the_end(entry)
            for access in (store, node)
            for entry in cast("Sequence[object]", access.args[1])
        )
        for node, *_ in launch
        if node is not store and target_tensor(node.args[0]) is own
    )


def _top_1s(
    graphs: Sequence[GraphInfo],
) -> dict[torch.fx.Node, tuple[int, list[torch.fx.Node]]]:
    """The top-1s of the kernel that the lanes of their rows hold, each with its root loop
    and its stores."""
    from ..device_ir import RootGraphInfo
    from .selection.ordered_selection import topk_outputs_keep_sort_lanes

    found: dict[torch.fx.Node, tuple[int, list[torch.fx.Node]]] = {}
    for root in graphs:
        if not isinstance(root, RootGraphInfo):
            continue
        for graph_id in sorted(graphs_within(graphs, root.graph_id)):
            graph = graphs[graph_id].graph
            for topk in graph.find_nodes(
                op="call_function", target=torch.ops.aten.topk.default
            ):
                if topk.args[1] == 1 and topk_outputs_keep_sort_lanes(topk):
                    stores = stores_of_the_result(topk)
                    found[topk] = (
                        root.graph_id,
                        [node for node in graph.nodes if node in stores],
                    )
    return found


def _is_repeated(stores: Sequence[torch.fx.Node]) -> bool:
    """Whether a store repeats the element of the top-1 with these ``stores``, each lane
    in its own column, or writes it through a stack tensor, which has no guard for the
    lane that holds an output."""
    return any(
        isinstance(store.args[0], tuple) or _repeats_along_the_lanes(store)
        for store in stores
    )


def _may_fill_their_columns(graphs: Sequence[GraphInfo]) -> bool:
    """Whether each lane may store the top-1s of ``graphs`` into its own column."""
    tensors: dict[int, torch.Tensor] = {}
    filled: dict[int, list[torch.fx.Node]] = {}
    for root_id, stores in _top_1s(graphs).values():
        if _is_repeated(stores):
            if not all(map(_lanes_have_their_own_columns, stores)):
                return False
        else:
            stores = [store for store in stores if _names_its_column(store)]
        if any(map(_has_an_index_on_other_lanes, stores)):
            return False
        if stores:
            filled.setdefault(root_id, []).extend(stores)
    for root_id, stores in filled.items():
        launch = _launch_accesses(graphs, root_id, tensors)
        root = graphs[root_id].graph
        if not _has_one_name_for_its_memory(launch, tensors, stores) or not all(
            _is_alone(store, launch, root, graphs) for store in stores
        ):
            return False
    return True


def top_1s_fill_their_columns(codegen: GenerateAST) -> bool:
    """Whether the top-1s of the kernel are stored into every column that their stores
    name.  Else each is stored into one, by the first lane of the sorted row
    (KNOWN_GAPS.md, cute-top-1-into-memory-that-another-access-may-touch).

    No other access of the launch may touch these columns (``_is_alone``), no memory that
    it writes may have a second name (``_has_one_name_for_its_memory``), and a lane that
    stores has to have a column of its own (``_lanes_have_their_own_columns``).  A kernel
    that is refused with the columns filled is generated again without
    (``CuteRegeneration.run``).

    There is one answer for the kernel.  With one for each top-1, a kernel that is
    refused for its second one would compile, with the first one still in one column.
    The launches of a kernel with an ``hl.barrier()`` are generated one by one, each from
    its own graphs: one that may not fill the columns refuses what those ahead of it
    have."""
    kernel = cute_env_state(CompileEnvironment.current())
    launch = cute_codegen_state(codegen)
    if (
        kernel.top_1s_fill_their_columns is not False
        and launch.top_1s_may_fill_their_columns is None
    ):
        allowed = _may_fill_their_columns(codegen.codegen_graphs)
        if kernel.top_1s_fill_their_columns and not allowed:
            raise exc.BackendUnsupported(
                "cute",
                "torch.topk with k = 1, stored into every column in one launch of the "
                "kernel and not in another",
            )
        launch.top_1s_may_fill_their_columns = allowed
        kernel.top_1s_fill_their_columns = allowed
    return bool(kernel.top_1s_fill_their_columns)


def every_lane_holds_a_top_1(topk: torch.fx.Node, codegen: GenerateAST) -> bool:
    """Whether every lane of the sorted row selects the one element of the top-1
    ``topk``, and stores it: where a store repeats it (``_is_repeated``).  Else the first
    lane alone holds it."""
    _, stores = _top_1s(codegen.codegen_graphs).get(topk, (0, ()))
    return _is_repeated(stores) and top_1s_fill_their_columns(codegen)


def cute_topk_store_mask_lane(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    lane_expr: str | None,
    k: int,
    sorted_row: int,
) -> str | None:
    """The guard that leaves a stored ``torch.topk`` column to the thread
    holding that column's flag of the store's ``extra_mask``.

    None for a top-1 in the column that the store's own index names
    (``top_1s_fill_their_columns``, no ``lane_expr``): a lane has the flag of that
    column.  Where the flags are not known to be there, the store is refused as below.

    Of the threads that hold output ``j`` (``lane_expr``: the lane's position
    along ``sorted_row``), the one whose own lane of the row the store is
    written through is ``j`` holds the column's flag.  An index without a
    row of its own (an ``hl.arange``) leaves loaded flags on the lanes of
    the mask's own last dim.

    The guard is for a mask whose flags may vary along the row: with their
    index, with loaded elements, or through a statement the walk does not
    place (``_flag_sources``).  Whatever computes a flag, the thread whose
    lane of the row is the stored column tests that column's.  A mask with
    one flag for the row is the same on every lane and needs no guard: the
    store keeps the code it had, in which each thread tests the flag of its
    own lane.  An expression of ranges that has one value in the range's
    columns other than "set" takes the guard where it can be given, because
    a lane past those columns computes another value.

    Where the guard cannot name the flag's thread, a store whose flags are
    taken to vary is refused: a load along the row below them, or an
    ``hl.arange`` along it that the walk reaches (``_flag_sources``; it does
    not look below an expression without data that has no value here, a
    scan of a range).  Any other mask may have one flag for the row, and
    the store is right as it is with such a mask: it is not refused there
    and keeps its code (``KNOWN_GAPS.md``,
    cute-topk-store-mask-without-a-thread-for-its-flags, for those that do
    vary).

    Loaded flags sit on the row the store is written through: a mask's dims
    are bound to the blocks the subscript addresses, a literal dim to the
    row that holds it by its size (``store_rebound_dims``).  An
    ``hl.arange`` finds the lanes of its length itself, and those are the
    row's only where its length is known to be the row's: the thread is not
    named for a literal length beside a row of symbolic size, nor for an
    index without a row under a mask of a range or one whose last dim is
    the dim of no one active row or tile.  Nor is it for a row whose loop
    the store is not part of (``_store_is_in_the_loop_of``), nor for rows
    that leave a column whose flag can be set without a thread that has
    both that flag and the column's selected value
    (``_flags_meet_outputs``, ``_columns_with_a_flag``).
    """
    assert state.fx_node is not None
    flags = state.proxy_arg(3)
    if not isinstance(flags, torch.Tensor) or flags.ndim == 0:
        return None
    constants = _Constants()
    sources = _flag_sources(state, state.fx_node.args[3], constants)
    if not (sources.known_to_vary or sources.unplaced or sources.constants):
        return None

    def no_thread_is_named(why: str) -> None:
        if sources.known_to_vary:
            raise exc.BackendUnsupported(
                "cute", f"torch.topk output stored under an extra_mask {why}"
            )

    env = CompileEnvironment.current()
    last_dim = flags.ndim - 1
    # The ranges that say where flags sit: those the flags vary with, and,
    # for a mask of nothing else, those of its one-value expressions.
    range_lengths = sources.ranges
    if not (sources.known_to_vary or sources.unplaced):
        range_lengths = sources.constants
    slot_sizes, slot_block_ids = _subscript_slot_dims(state, tensor, subscript)
    row = slot_block_ids[-1] if slot_block_ids else None
    through_a_row = row is not None
    if not through_a_row:
        # Loaded flags alone name the lanes of the mask's own last dim.  A
        # range finds lanes of its length itself, and a dim of that size may
        # be another's (a tile of as many rows as the mask has columns).
        if sources.loaded and not range_lengths and lane_expr is not None:
            row = _resolve_dim_block_id(state.codegen, flags, last_dim)
        unknown = (
            "whose last dim is the dim of no one row or tile, through an index "
            "that names no row"
        )
    else:
        if not all(
            env.get_block_id(length) == row or env.known_equal(length, slot_sizes[-1])
            for length in range_lengths
        ):
            row = None
        unknown = (
            "computed from or loaded through an hl.arange whose length is not "
            "known to be that of the row it is stored through (a literal "
            "length beside a row of symbolic size)"
        )
    if row is None:
        return no_thread_is_named(
            f"{unknown}: the lanes that hold its flags are not known where "
            "the output is stored. Build the mask from a loaded row of the "
            f"stored width, or {_STORE_WHOLE}"
        )
    if not _store_is_in_the_loop_of(state, row):
        return no_thread_is_named(
            "with a flag per column whose row is rolled in a loop of its own "
            "(reduction_loops): the store comes after that loop and would "
            f"test the flags of its last trip. Leave that row unrolled, or "
            f"{_STORE_WHOLE}"
        )
    if lane_expr is None:
        return None
    if not _flags_meet_outputs(
        state,
        row,
        sorted_row,
        _columns_with_a_flag(constants, state.fx_node.args[3], k),
        held=sources.loaded or sources.unplaced,
    ):
        return no_thread_is_named(
            "with a flag per column whose row shares a thread axis with the "
            "sorted dim on other threads or in vectors: no thread holds both "
            "a column's flag and its selected value. Move the loop into a "
            f"kernel of its own, or {_STORE_WHOLE}"
        )
    if row == sorted_row:
        # The sorted row is the row stored through: a lane holds its own flag.
        return None
    if through_a_row:
        held_at = _cute_active_index_var(state, row)
        assert held_at is not None
    else:
        held_at = cute_serial_axis(
            state, flags, last_dim, "a torch.topk store under an extra_mask"
        ).position
    return f"({held_at}) == ({lane_expr})"
