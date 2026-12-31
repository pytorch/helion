from __future__ import annotations

import contextlib
import enum
import functools
import itertools
import math
import threading
import typing
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Protocol
from typing import cast
import weakref

import torch
from torch._inductor import inductor_prims
from torch._prims_common import is_integer_dtype
from torch._prims_common import is_non_overlapping_and_dense_or_false
from torch.overrides import BaseTorchFunctionMode
from torch.utils._pytree import tree_leaves
from torch.utils._pytree import tree_map_only
from torch.utils.weak import WeakIdKeyDictionary

from .. import exc
from .._compiler.compile_environment import CompileEnvironment
from .._compiler.compile_environment import NoCurrentEnvironment
from .._compiler.compile_environment import tls as ce_tls
from .._compiler.utils import indexed_dims
from .._utils import convert_size_arg
from .._utils import convert_tile_indices_to_slices
from .._utils import create_shape_matching_slices

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import TracebackType
    from typing_extensions import Self

    from torch._prims_common import DeviceLikeType

    from .. import Config
    from ..language.ref_tile import RefTile
    from .settings import Settings

    class _RefModeTLS(Protocol):
        context: RefModeContext | None


# Thread-local storage for RefModeContext
ref_mode_tls: _RefModeTLS = typing.cast("_RefModeTLS", threading.local())


class RefMode(enum.Enum):
    """Reference mode for kernel execution."""

    OFF = "off"
    EAGER = "eager"


def is_ref_mode_enabled(settings: Settings) -> bool:
    """Check if ref mode is enabled based on settings."""
    return settings.ref_mode != RefMode.OFF


def is_in_ref_mode_context() -> bool:
    """Check if we're currently executing in ref mode context.

    This checks if there's a current CompileEnvironment with ref mode enabled.
    """
    try:
        env = CompileEnvironment.current()
        return is_ref_mode_enabled(env.settings)
    except NoCurrentEnvironment:
        return False


def dispatch_reference(
    function: object, reference: Callable[..., object], args: tuple[object, ...]
) -> object:
    """Keep backend-selected semantic policies consistent in eager validation."""
    env = CompileEnvironment.current()
    context = RefModeContext.current()
    context.ref_impl_depth += 1
    try:
        matched, result = env.backend.reference_override(function, args)
        if matched:
            return result
        return reference(*args)
    finally:
        context.ref_impl_depth -= 1


# Names a device load in the error for a store into it.
DEVICE_LOAD_NAME = "<loaded inside hl.tile/hl.grid>"
# Marks the copies ``device_load`` returns.
_DEVICE_LOAD_ATTR = "_helion_ref_device_load"


def device_load(value: torch.Tensor) -> torch.Tensor:
    """``value``, a subscript of a tensor in device code, as a load.

    A load is a value in compiled code; a view would change with later stores
    to (or in-place ops on) its base.  A view is copied, and the copy marked
    so a store into it can be refused, as compiled code refuses a store into
    a device tensor.
    """
    # Inference tensors do not track views, even for a zero-stride expand.
    if not value._is_view() and not value.is_inference():
        return value
    copy = value.clone()
    setattr(copy, _DEVICE_LOAD_ATTR, True)
    return copy


def is_device_load(target: object) -> bool:
    """Whether ``target`` is a copy ``device_load`` returned: a value, which a
    store or atomic cannot target."""
    return getattr(target, _DEVICE_LOAD_ATTR, False)


def cartesian_indices(indices: list[Any]) -> list[Any]:
    """Expand two or more one-dimensional integer index tensors to their product.

    Compiled Helion indexes with several one-dimensional tensors as a
    cartesian tile, one dim per indexer (as ``hl.load`` / ``hl.store`` do in
    ref mode); plain PyTorch indexing would pair them elementwise.  Any other
    index list is returned unchanged, and so is one that holds a mask:
    compiled code refuses a mask in an index, so there is no compiled layout
    to follow, and PyTorch pairs a mask's elements with the index tensors'.
    """
    positions = [
        i
        for i, idx in enumerate(indices)
        if type(idx) is torch.Tensor and is_integer_dtype(idx.dtype)
    ]
    if (
        len(positions) < 2
        or any(indices[i].ndim != 1 for i in positions)
        or any(type(idx) is torch.Tensor and idx.dtype == torch.bool for idx in indices)
    ):
        return indices
    grids = torch.meshgrid(
        *index_tensors_of_one_dtype([indices[i] for i in positions]), indexing="ij"
    )
    indices = [*indices]
    for i, grid in zip(positions, grids, strict=True):
        indices[i] = grid
    return indices


def index_tensors_of_one_dtype(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """``tensors`` for ``torch.meshgrid``, which takes one dtype only: integer
    index tensors of several dtypes (a tile's int32 index beside an int64
    index tensor) are promoted to their common one.  Any other list is
    returned as it is."""
    dtypes = {tensor.dtype for tensor in tensors}
    if len(dtypes) > 1 and all(is_integer_dtype(dtype) for dtype in dtypes):
        dtype = functools.reduce(torch.promote_types, dtypes)
        return [tensor.to(dtype) for tensor in tensors]
    return tensors


def _is_integer_offset(idx: object) -> bool:
    return (
        type(idx) is torch.Tensor or type(idx) is torch.nn.Parameter
    ) and is_integer_dtype(idx.dtype)


def _is_scalar_integer(idx: object) -> bool:
    """A tile is an integer size, but its subscript keeps a dimension."""
    from ..language.ref_tile import RefTile

    return isinstance(idx, int) and not isinstance(idx, RefTile)


def _index_operands(indices: list[Any], *, separate: bool) -> list[Any]:
    """Widen integer offsets at the access, after kernel arithmetic.

    PyTorch takes uint8 tensors as masks and rejects integer dtypes
    other than int32 and int64. Keep the existing handling of layouts
    where a conversion can turn an indexing error into the wrong pairs,
    such as a scalar beside several adjacent vectors (KNOWN_GAPS.md).
    Independent products already have a layout before widening.
    """
    positions = _integer_index_tensors(indices)
    result = [*indices]
    for i in positions:
        if type(result[i]) is torch.nn.Parameter:
            result[i] = result[i].detach()
    if len(positions) > 1 and not separate:
        ranks = [result[i].ndim for i in positions]
        consecutive = positions[-1] - positions[0] + 1 == len(positions)
        if (max(ranks) > 1 and not consecutive) or (
            max(ranks) == 1 and 0 in ranks and ranks.count(1) > 1
        ):
            return result
    for i in positions:
        offset = result[i]
        if offset.dtype not in (torch.int32, torch.int64):
            wide = offset.to(torch.int64)
            if offset.dtype == torch.uint64:
                # A set high bit cannot be in range. Do not turn it into
                # a legal negative index such as -1 for an unmasked load.
                wide = torch.where(wide < 0, torch.iinfo(torch.int64).max, wide)
            offset = wide
        result[i] = offset
    return result


def _independent_axes(idx: torch.Tensor) -> list[int]:
    """As in CompileEnvironment._tensor_indexer_dims, a row or column
    contributes one axis. Preserve an axis clipped to one live lane even
    beside other non-unit axes. A scalar contributes none.
    """
    if idx.ndim == 0:
        return []
    axes = {dim for dim, size in enumerate(idx.shape) if size != 1}
    context = getattr(ref_mode_tls, "context", None)
    if context is not None:
        for tail in context.func_mode.tile_tails:
            axes.update(tail.axes(idx))
    return sorted(axes) or [0]


def _separated_group(tensor: torch.Tensor, indices: list[Any]) -> list[Any] | None:
    """Find separated index tensors before dropping new axes, scalar
    tensors or tiles. All-vector products already have their own layout.
    An ellipsis spanning no dimensions disappears before grouping.
    """
    from ..language.ref_tile import RefTile

    positions = _integer_index_tensors(indices)
    if len(positions) < 2 or positions[-1] - positions[0] + 1 == len(positions):
        return None
    ranks = [indices[i].ndim for i in positions]
    if all(rank == 1 for rank in ranks) or sum(ranks) < 2:
        return None
    if not all(
        i in positions
        or idx is None
        or idx is Ellipsis
        or isinstance(idx, (RefTile, slice))
        or (isinstance(idx, int) and not isinstance(idx, bool))
        for i, idx in enumerate(indices)
    ):
        return None
    if any(idx is Ellipsis for idx in indices):
        missing = tensor.ndim - sum(
            idx is not None and idx is not Ellipsis for idx in indices
        )
        if missing < 0 or sum(idx is Ellipsis for idx in indices) > 1:
            return None
        if missing == 0 and all(
            i in positions or indices[i] is Ellipsis
            for i in range(positions[0], positions[-1])
        ):
            return None
        indices = [
            entry
            for idx in indices
            for entry in ([slice(None)] * missing if idx is Ellipsis else [idx])
        ]
    return indices


def _pair_matrix_indices(indices: list[Any]) -> bool:
    """Keep Triton's eager-compatible pairs for true multi-axis indexers.

    A row or column with inserted singleton dimensions is a single
    independent axis. A matrix and a vector (or another matrix) can
    instead share trailing lanes, even across an integer, slice or tile.
    See index-tensor-of-several-dims-apart-from-another-index-tensor.
    """
    positions = _integer_index_tensors(indices)
    if len(positions) < 2 or not any(
        indices[i] is not None and i not in positions
        for i in range(positions[0], positions[-1])
    ):
        return False
    tensors = [indices[i] for i in positions if indices[i].ndim]
    if len(tensors) < 2 or not any(t.ndim > 1 for t in tensors):
        return False
    # The backends using SubscriptIndexing share its pairing policy,
    # including front ends that do not use Triton's compiler.
    if not RefModeContext.current().env.backend.refuses_paired_index_lanes_per_config:
        return False
    sizes: dict[int, int] = {}
    for t in tensors:
        if len(_independent_axes(t)) != t.ndim:
            return False
        for dim, size in enumerate(t.shape, -t.ndim):
            if size != 1 and sizes.setdefault(dim, size) != size:
                return False
    return True


def separate_index_tensors(
    tensor: torch.Tensor, indices: list[Any]
) -> list[Any] | None:
    """Independent axes for atomics. Their regular layout already
    broadcasts a group of matrix indices at the first one's position.
    """
    group = _separated_group(tensor, indices)
    if group is None or _pair_matrix_indices(group):
        return None
    return [
        idx.reshape([idx.size(d) for d in _independent_axes(idx)])
        if _is_integer_offset(idx) and idx.ndim > 1
        else idx
        for idx in group
    ]


def _separated_axes(indices: list[Any]) -> tuple[list[tuple[int, list[int]]], int]:
    """For each index, its first result dimension and contributing axes."""
    paired = _pair_matrix_indices(indices)
    group_rank = max(indices[i].ndim for i in _integer_index_tensors(indices))
    group_end = None
    layout = []
    rank = 0
    for idx in indices:
        if paired and _is_integer_offset(idx):
            if group_end is None:
                rank += group_rank
                group_end = rank
            layout.append((group_end - idx.ndim, list(range(idx.ndim))))
        else:
            axes = (
                _independent_axes(idx)
                if _is_integer_offset(idx)
                else ([] if _is_scalar_integer(idx) else [0])
            )
            layout.append((rank, axes))
            rank += len(axes)
    return layout, rank


def independent_coordinates(tensor: torch.Tensor, indices: list[Any]) -> list[Any]:
    """Place separated index groups, tiles and slices in subscript order.

    Build an explicit coordinate grid so PyTorch neither moves the
    advanced indices to the front nor pairs independent axes.
    """
    from ..language.ref_tile import RefTile

    # Decide which axes survive before widening drops the tile marks.
    layout, rank = _separated_axes(indices)
    widened = _index_operands(indices, separate=True)
    coords = slice_indices(
        tensor,
        [idx.index if isinstance(idx, RefTile) else idx for idx in widened],
    )
    positions = _integer_index_tensors(coords)
    for i in positions:
        coord = coords[i]
        start, axes = layout[i]
        coords[i] = coord.reshape(
            (1,) * start
            + tuple(coord.size(d) for d in axes)
            + (1,) * (rank - start - len(axes))
        )
    for i, grid in zip(
        positions, torch.broadcast_tensors(*(coords[i] for i in positions)), strict=True
    ):
        if rank == 1 and _zero_dim_index(widened[i]):
            coords[i] = widened[i]
        else:
            coords[i] = grid
    return coords


def positional_index(
    tensor: torch.Tensor, indices: list[Any], *, normalize: bool = True
) -> tuple[list[Any], list[int], int, bool]:
    """``indices`` with an entry at the position of every dim of ``tensor``
    that it indexes; the dims of the indexed result that its ``None`` entries
    add, the rank of that result and whether its indices need an explicit
    product (independent_coordinates).

    The handlers of device-code subscripts and the reference implementations
    of ``hl.load`` and ``hl.store`` match an entry of an index with the dim
    of the tensor at its position: for the bounds of an index tensor and for
    the extent of a slice.  A ``None`` indexes no dim and an ``...`` stands
    for several, so behind either the entries sit at other positions than
    the dims they index.  Here the ``...`` becomes the full slices it stands
    for, as the compiler writes it, and the ``None`` entries leave the index;
    a load gets their dims of size one back (``with_new_axes``) and a store's
    value loses them (``without_new_axes``).  The dims are those of the
    result as compiled code lays it out: one for a ``None``, a slice, a tile
    and each index tensor of a Cartesian product, the dims of their
    broadcast shape, where the first of them is, for other index tensors,
    none for an integer.

    Adjacent index tensors keep their broadcast layout. Mixed indices
    containing a mask or a non-integer tensor retain PyTorch's layout.
    """
    from ..language.ref_tile import RefTile

    # A meshgrid that hl.store built from an ambiguous index can come
    # back through the subscript handler as a group of adjacent tensors.
    # Only widen the user's original index, never the reshaped grid.
    if normalize:
        indices = live_indices(indices)
        group = _separated_group(tensor, indices)
        if group is not None:
            layout, rank = _separated_axes(group)
            positional = [idx for idx in group if idx is not None]
            new_axes = [layout[i][0] for i, idx in enumerate(group) if idx is None]
            rank += tensor.ndim - len(positional)
            positional.extend([slice(None)] * (tensor.ndim - len(positional)))
            return positional, new_axes, rank, True
        indices = _index_operands(indices, separate=False)
    if not any(idx is None or idx is Ellipsis for idx in indices):
        return indices, [], 0, False
    tensors = [i for i, idx in enumerate(indices) if type(idx) is torch.Tensor]
    cartesian = all(indices[i].ndim == 1 for i in tensors)
    if (
        sum(idx is Ellipsis for idx in indices) > 1
        or not all(
            idx is None
            or idx is Ellipsis
            or isinstance(idx, (slice, RefTile))
            or (isinstance(idx, int) and not isinstance(idx, bool))
            or (
                type(idx) is torch.Tensor
                and is_integer_dtype(idx.dtype)
                and idx.ndim > 0
            )
            for idx in indices
        )
        or (not cartesian and tensors != list(range(tensors[0], tensors[-1] + 1)))
    ):
        return indices, [], 0, False
    taken = sum(idx is not None and idx is not Ellipsis for idx in indices)
    positional: list[Any] = []
    new_axes: list[int] = []
    rank = 0
    for i, idx in enumerate(indices):
        if idx is None:
            new_axes.append(rank)
            rank += 1
        elif idx is Ellipsis:
            positional.extend([slice(None)] * (tensor.ndim - taken))
            rank += tensor.ndim - taken
        else:
            positional.append(idx)
            if _is_scalar_integer(idx):
                continue
            if type(idx) is not torch.Tensor or cartesian:
                rank += 1
            elif i == tensors[0]:
                rank += len(
                    torch.broadcast_shapes(*(indices[t].shape for t in tensors))
                )
    rank += tensor.ndim - len(positional)
    return positional, new_axes, rank, False


def _integer_index_tensors(indices: list[Any]) -> list[int]:
    """The positions of the integer index tensors of ``indices``."""
    return [i for i, idx in enumerate(indices) if _is_integer_offset(idx)]


_INDEX_TENSOR_PAST_LAST_DIM = (
    "reference mode has no layout for this index: a None or an ... stands in "
    "front of an index tensor at a position past the tensor's last dim, and "
    "the index tensors are not all one-dimensional, or a zero-dimensional "
    "one stands beside them"
)


def refuse_index_tensor_past_last_dim(
    tensor: torch.Tensor, indices: list[Any], number_stored: bool = False
) -> None:
    """Raise for an index that ``positional_index`` left as it is although a
    ``None`` or an ``...`` stands in front of its last index tensor, where
    two of its index tensors have dims and the last one stands at a position
    past ``tensor``'s last dim.

    Two spellings put an index tensor past the last dim
    with no layout here: an ``...`` that stands for no dim between index
    tensors that are not both one-dimensional (``x[r, ..., c]`` for ``x`` of
    two dims), and a ``None`` in front of a zero-dimensional index tensor
    with two more beside it (``x[None, row, r, c]``).  Each raised before
    the entries were matched with the dims they index, for the bound of the
    index tensor past the last dim, and each stays an error.  Matched with
    their dims, the index tensors stand next to each other and PyTorch
    broadcasts them together, a layout that compiled code does not share:
    for such an index Triton's code has the pairs, or the product where a
    number is stored and no shape is compared, or does not run, and CuTe's
    code has the product where it compiles (KNOWN_GAPS.md,
    ``tile-index-and-range-pair-by-block`` and
    ``zero-dim-index-counts-among-index-tensors``).

    Two indexes are not refused.  One in which a single index tensor has
    dims: PyTorch's layout is its only one.  And, with ``number_stored``, the
    store of a number or of a zero-dimensional tensor through index tensors
    that form a product (``_index_tensors_form_a_product``, a column and a
    row): it writes the elements that every layout reaches.  A load and the
    store of a tensor through the same index tensors stay refused: their
    result also depends on the order and the rank that a layout gives the
    dims.  The shapes are those of the call, so an index whose tensors pair
    in a block of several elements raises there and is a product, and
    stored, in blocks of one element.
    """
    tensors = _integer_index_tensors(indices)
    if (
        sum(indices[i].ndim > 0 for i in tensors) > 1
        and any(idx is None or idx is Ellipsis for idx in indices[: tensors[-1]])
        and tensors[-1] >= tensor.ndim
        and not (
            number_stored
            and not any(idx is None for idx in indices[tensors[0] : tensors[-1]])
            and _index_tensors_form_a_product(indices)
        )
    ):
        raise IndexError(_INDEX_TENSOR_PAST_LAST_DIM)


def _index_tensors_form_a_product(indices: list[Any]) -> bool:
    """Whether no dim of the broadcast shape of the integer index tensors of
    ``indices`` takes more than one element from two of them (their shapes
    aligned from the last dim, as PyTorch broadcasts them).  PyTorch then
    indexes the product of their elements, the elements that every layout
    of them reaches, so a number stored through them has one result."""
    shapes = [indices[i].shape for i in _integer_index_tensors(indices)]
    return all(
        sum(len(shape) >= dim and shape[-dim] > 1 for shape in shapes) <= 1
        for dim in range(1, max(map(len, shapes), default=0) + 1)
    )


def refuse_bool_before_index_tensors(tensor: torch.Tensor, indices: list[Any]) -> None:
    """Raise for a subscript's index with a bool entry, a Python bool or a
    zero-dimensional bool tensor, and an integer index tensor at a position
    past ``tensor``'s last dim.

    Such a bool takes no dim (``entry_dims``), so an index tensor behind it
    indexes a dim that exists from a position that is one further.  These
    handlers raised for the index before they matched entries with dims:
    the bound of an index tensor was taken from its position.  Matched with
    their dims, one index tensor behind a bool would give PyTorch's layout,
    and two or more behind a Python bool their product with the axis that
    ``True`` adds, which is no reference's result (PyTorch pairs the index
    tensors beside a bool).  Compiled code refuses a bool entry and a mask
    (``refuse_bool_index_entry``), so there is no compiled layout to
    follow, and the index stays the error it was.

    A Python bool behind the last index tensor, or in front of index
    tensors that all still stand at dims of the tensor, keeps the layout it
    had: one index tensor as PyTorch lays it out, two or more as their
    product.  The bound of each index tensor is the size of the dim it
    indexes, where it was that of the dim at its position.  A
    zero-dimensional bool tensor beside two or more index tensors is a
    mask: ``cartesian_indices`` leaves such an index as it is, and PyTorch
    pairs the index tensors.
    """
    flags = [
        idx
        for idx in indices
        if isinstance(idx, bool)
        or (type(idx) is torch.Tensor and idx.dtype == torch.bool and idx.ndim == 0)
    ]
    if not flags:
        return
    tensors = [
        position
        for position, idx in enumerate(indices)
        if type(idx) is torch.Tensor and is_integer_dtype(idx.dtype)
    ]
    if tensors and tensors[-1] >= tensor.ndim:
        raise IndexError(
            f"the bool {bool(flags[0])!r} in an index puts an index tensor at "
            f"position {tensors[-1]}, past the tensor's {tensor.ndim} dims: "
            "PyTorch reads a bool as a mask, not as an index; compiled code "
            "refuses a bool entry"
        )


def refuse_none_beside_zero_dim_index_tensor(
    tensor: torch.Tensor, indices: list[Any]
) -> None:
    """Raise for an index of ``hl.store``, as written, that has a
    zero-dimensional integer index tensor and two or more one-dimensional
    ones, all of them at consecutive positions, and a ``None`` in front of
    them that puts the last index tensor or tile of the index at a position
    past ``tensor``'s last dim.

    ``hl.store`` lays one-dimensional index tensors out as a product.
    Compiled code broadcasts them where a zero-dimensional index tensor
    stands next to them (KNOWN_GAPS.md,
    ``zero-dim-index-counts-among-index-tensors``), so the two differ,
    with and without the ``None``.  With the ``None`` in front of an index
    that names every dim this handler raised before it laid a ``None`` out
    (the position, as in ``refuse_index_tensor_past_last_dim``;
    ``hl.store`` indexes with its tiles as index tensors), and the form
    stays an error rather than one more that differs.  Index tensors that
    another entry separates, a tile, a slice or an integer, are a product
    in compiled code as well and are not refused.
    """
    from ..language.ref_tile import RefTile

    tensors = _integer_index_tensors(indices)
    ranks = [indices[i].ndim for i in tensors]
    if not (
        0 in ranks
        and sum(rank > 0 for rank in ranks) > 1
        and max(ranks) == 1
        and tensors == list(range(tensors[0], tensors[-1] + 1))
    ):
        return
    in_front = any(idx is None for idx in indices[: tensors[0]])
    last = max(
        i for i, idx in enumerate(indices) if i in tensors or isinstance(idx, RefTile)
    )
    if in_front and last >= tensor.ndim:
        raise IndexError(
            "reference mode has no layout for a None beside a zero-dimensional "
            "index tensor that stands next to one-dimensional ones: compiled "
            "code broadcasts those index tensors"
        )


def _mask_rank(idx: object) -> int | None:
    """Number of source dimensions consumed by a Boolean index."""
    if isinstance(idx, bool):
        return 0
    if type(idx) is torch.Tensor and idx.dtype == torch.bool:
        return idx.ndim
    return None


def entry_dims(tensor: torch.Tensor, indices: list[Any]) -> list[int | None]:
    """The dim of ``tensor`` that each entry of ``indices`` indexes, by the
    mapping the compiler uses for its subscripts (``utils.indexed_dims``:
    none for a ``None`` and an ``...``), with a mask counted for as many
    dims as it has (its first one is returned) and a bool for none, as
    PyTorch indexes with them.  Positions and dims agree in the indices that
    ``positional_index`` returns; they differ behind a mask of several dims
    and in an index it leaves as it is."""
    spread: list[Any] = []
    first: list[int] = []
    for idx in indices:
        first.append(len(spread))
        if (rank := _mask_rank(idx)) is not None:
            spread.extend([idx] * rank if rank else [None])
        else:
            spread.append(idx)
    dims = indexed_dims(tensor.ndim, spread)
    return [dims[position] for position in first]


def broadcast_singleton_tile_load(
    tensor: torch.Tensor, indices: list[Any]
) -> tuple[torch.Tensor, list[Any]]:
    """Expand a singleton input axis to the live lanes of its bare tile.

    Keep a tile as a tile so the other index tensors still follow their
    own broadcast rules. Rebase just this read to zero, even when a
    later tile starts past the source or the final tile is short.
    """
    from ..language.ref_tile import RefTile

    if not any(isinstance(idx, RefTile) for idx in indices):
        return tensor, indices
    shape = list(tensor.shape)
    rebased = indices
    for position, dim in enumerate(entry_dims(tensor, indices)):
        tile = indices[position]
        if (
            isinstance(tile, RefTile)
            and dim is not None
            and 0 <= dim < len(shape)
            and shape[dim] == 1
        ):
            length = tile._slice.stop - tile._slice.start
            shape[dim] = length
            if tile._slice.start != 0:
                if rebased is indices:
                    rebased = list(indices)
                rebased[position] = RefTile(0, length, tile._block_size, 0, length)
    if shape != list(tensor.shape):
        tensor = tensor.expand(shape)
    return tensor, rebased


def _zero_dim_index(idx: object) -> bool:
    return isinstance(idx, torch.Tensor) and idx.ndim == 0 and _is_integer_offset(idx)


def zero_dim_indices_as_integers(tensor: torch.Tensor, indices: list[Any]) -> list[Any]:
    """``indices``, as written, with its 0-d index tensors as the integers
    they hold, where each value is inside its dim. Allow at most one
    vector beside them, along with tiles, slices, integers, ``None`` or
    ``...``. Any other index is returned as it is.

    The reference implementations of ``hl.load`` and ``hl.store`` lay their
    index tensors out as a product, one dim of the indexed elements for each.
    A 0-d index tensor got a dim of one element there.  Ahead of a tile that
    dim broadcast away; behind a tile, beside a slice and beside a ``None``
    the elements had another shape than the value stored into them or the
    target the load is assigned to, and the statement raised.  Compiled code
    indexes through a 0-d index tensor as through an integer, which takes no
    dim; the handlers of a subscript leave it to PyTorch's indexing, which
    gives it none either.

    Left as they are: an index with more than one vector or with a
    higher-rank index tensor (beside two vectors compiled code counts
    a 0-d index among
    the index tensors it broadcasts: ``KNOWN_GAPS.md``,
    ``zero-dim-index-counts-among-index-tensors``); a 0-d index outside its
    dim, one below zero too, an element out of range of an index tensor
    (``index-tensor-out-of-bounds``; under a mask
    ``zero_dim_indices_under_a_mask`` masks the access); and one of another
    dtype, such as a boolean mask.
    """
    found = _zero_dim_index_values(tensor, indices)
    if not found or any(not 0 <= value < size for _, value, size in found):
        return indices
    integers = [*indices]
    for position, value, _ in found:
        integers[position] = value
    return integers


def _zero_dim_index_values(
    tensor: torch.Tensor, indices: list[Any]
) -> list[tuple[int, int, int]] | None:
    """The position, the value and the size of its dim for each 0-d index
    tensor of ``indices`` in the layouts with at most one vector that
    ``zero_dim_indices_as_integers`` handles. None for any other index."""
    dims = entry_dims(tensor, indices)
    found = []
    vector = False
    for position, idx in enumerate(indices):
        if not isinstance(idx, torch.Tensor):
            continue
        dim = dims[position]
        if not vector and idx.ndim == 1 and _is_integer_offset(idx):
            vector = True
            continue
        if not _zero_dim_index(idx) or dim is None:
            return None
        found.append((position, int(idx.item()), tensor.size(dim)))
    return found


def zero_dim_indices_under_a_mask(
    tensor: torch.Tensor, indices: list[Any]
) -> tuple[list[Any], bool]:
    """For an ``hl.load`` or an ``hl.store`` with an ``extra_mask``:
    ``indices``, as written, with its 0-d index tensors as integers, and
    whether one of them lies outside its dim, which masks the whole access.

    Under a mask an element of an index tensor outside ``[0, size)`` is out
    of range, one below zero too: the load reads it as masked and the store
    leaves it out.  For a 0-d index
    tensor that is every element of the access.  Left an index tensor, it
    would take a dim in the layouts of the masked paths, whose shapes agree
    with the mask's only where that dim of one element broadcasts away,
    ahead of a tile; not behind a tile, beside a slice or beside a ``None``.
    So a 0-d index outside its dim becomes the integer 0, which addresses
    elements that exist, and the caller masks every element; one inside its
    dim becomes the integer it holds (``zero_dim_indices_as_integers``).

    The indexes taken are those of ``zero_dim_indices_as_integers``; any
    other index is returned as it is. An empty dim masks the whole
    access, and a load gathers from the stand-in in _ref_gather_source.
    """
    found = _zero_dim_index_values(tensor, indices)
    if not found:
        return indices, False
    integers = [*indices]
    masked_out = False
    for position, value, size in found:
        inside = 0 <= value < size
        masked_out = masked_out or not inside
        integers[position] = value if inside else 0
    return integers, masked_out


def with_new_axes(result: torch.Tensor, new_axes: list[int]) -> torch.Tensor:
    """``result``, indexed without the ``None`` entries of an index, with the
    dims of size one that they add (``positional_index``)."""
    for axis in new_axes:
        result = result.unsqueeze(axis)
    return result


def without_new_axes(
    value: torch.Tensor, new_axes: list[int], rank: int, refuse: bool = False
) -> torch.Tensor:
    """``value``, which is stored at an index with ``None`` entries, without
    the dims of size one that those add to the indexed elements, of ``rank``
    dims (``positional_index``).  A value of fewer dims lacks the leading
    ones, and a value of more dims has others in front.  With ``refuse``, a
    value with a dim of another size there raises, as the indexed
    assignment does that keeps the ``None``: without its ``None`` the index
    could take such a value where the value has fewer dims than the
    elements.  Without it the dim is left as it is."""
    offset = value.dim() - rank
    for axis in reversed(new_axes):
        if axis + offset < 0:
            continue
        if value.size(axis + offset) == 1:
            value = value.squeeze(axis + offset)
        elif refuse:
            raise RuntimeError(
                f"shape mismatch: value tensor of shape {list(value.shape)} "
                f"has {value.size(axis + offset)} elements along the dim of "
                "the index's None, which has one"
            )
    return value


def slice_indices(tensor: torch.Tensor, indices: list[Any]) -> list[Any]:
    """``indices`` with every slice as an index tensor of the elements it
    selects along its dim of ``tensor``, so that the sliced axes join the
    cartesian product (or the broadcast) of the index tensors in place."""
    dtype = next(
        (idx.dtype for idx in indices if isinstance(idx, torch.Tensor)), torch.int64
    )
    result = []
    for dim, idx in enumerate(indices):
        if isinstance(idx, slice):
            if isinstance(idx.step, int) and idx.step <= 0:
                # Refused by compiled code and by PyTorch indexing alike.
                raise exc.InvalidSliceStep(idx)
            # Counted as a range: an empty slice may stop before it starts,
            # which torch.arange refuses as bounds.
            chosen = range(*idx.indices(tensor.size(dim)))
            idx = torch.arange(
                chosen.start,
                chosen.start + len(chosen) * chosen.step,
                chosen.step,
                device=tensor.device,
                dtype=dtype,
            )
        result.append(idx)
    return result


def enclosed_slice_indices(tensor: torch.Tensor, indices: list[Any]) -> list[Any]:
    """Turn the slices and tiles of ``indices`` into index tensors when one of
    them lies between two one-dimensional integer index tensors.

    PyTorch moves the dims of index tensors that a slice separates to the
    front of the result; compiled Helion keeps every dim at its index's
    position.  As index tensors the sliced axes join the cartesian product
    of the others (``cartesian_indices``) in place.  Any other index list is
    returned unchanged: one with an index tensor of another rank or dtype
    keeps the layout it had.  The callers take ``None`` and ``...`` out of
    the index first (``positional_index``).
    """
    tensors = {i: idx for i, idx in enumerate(indices) if type(idx) is torch.Tensor}
    sliced = list(cast("tuple[Any, ...]", convert_tile_indices_to_slices((*indices,))))
    if (
        len(tensors) < 2
        or any(
            idx.ndim != 1 or not is_integer_dtype(idx.dtype) for idx in tensors.values()
        )
        or not any(
            isinstance(idx, slice) for idx in sliced[min(tensors) : max(tensors)]
        )
        # An entry of another kind does not index the dim at its position.
        or not all(isinstance(idx, (torch.Tensor, slice, int)) for idx in sliced)
    ):
        return indices
    return slice_indices(tensor, sliced)


class NoCurrentRefModeContext(RuntimeError):
    """Raised when RefModeContext.current() is called but no context is active."""


class RefModeContext:
    """Context manager to enable ref mode execution."""

    device_ctx: torch.device

    def __init__(self, env: CompileEnvironment, config: Config | None) -> None:
        self.env = env
        self.func_mode = RefModeTorchFunctionMode()
        self.device_ctx = torch.device(env.device)  # pyrefly: ignore[read-only]
        self.config = config
        self.rng_seed_slot_count = 0
        # How many device loops (``hl.tile`` / ``hl.grid``) enclose the code
        # running now; zero in host code.
        self.device_loop_depth = 0
        # How many Helion API reference implementations are running; what
        # they index internally is never a value of the kernel.
        self.ref_impl_depth = 0
        self._initial_rng_state: torch.Tensor | None = None
        self._rng_seed_buffer: torch.Tensor | None = None
        self._exit_stack = contextlib.ExitStack()

    def __enter__(self) -> Self:
        assert getattr(ref_mode_tls, "context", None) is None, (
            "RefModeContext already active"
        )
        ce_tls.env = self.env
        ref_mode_tls.context = self
        with self._exit_stack as stack:
            stack.callback(self._clear_current)
            stack.enter_context(self.device_ctx)
            self._initial_rng_state = self._get_rng_state().clone()
            stack.enter_context(self.func_mode)
            self._exit_stack = stack.pop_all()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        self._exit_stack.__exit__(exc_type, exc_val, exc_tb)
        return False

    @staticmethod
    def _clear_current() -> None:
        ref_mode_tls.context = None
        ce_tls.env = None

    @staticmethod
    def current() -> RefModeContext:
        """Get the currently active RefModeContext.

        Returns:
            The active RefModeContext

        Raises:
            NoCurrentRefModeContext: If no RefModeContext is active
        """
        try:
            if (context := ref_mode_tls.context) is not None:
                return context
        except AttributeError:
            pass
        raise NoCurrentRefModeContext from None

    @staticmethod
    def has_current() -> bool:
        """Check if a RefModeContext is currently active."""
        try:
            RefModeContext.current()
            return True
        except NoCurrentRefModeContext:
            return False

    @property
    def in_device_code(self) -> bool:
        """Whether the code running now is the kernel's own device code:
        inside an ``hl.tile`` / ``hl.grid`` loop and outside the reference
        implementation of a Helion API."""
        return bool(self.device_loop_depth) and not self.ref_impl_depth

    def allocate_rng_seed_slot(self) -> int:
        seed_slot = self.rng_seed_slot_count
        self.rng_seed_slot_count += 1
        return seed_slot

    def lookup_rng_seed(self, index: int) -> torch.Tensor:
        if self._rng_seed_buffer is None or index >= len(self._rng_seed_buffer):
            self._rng_seed_buffer = self._replay_rng_seed_buffer(index + 1)
        return self._rng_seed_buffer[index].clone()

    def _get_rng_state(self) -> torch.Tensor:
        if self.device_ctx.type == "cpu":
            return torch.random.get_rng_state()
        device_mod = torch.get_device_module(self.device_ctx)
        return device_mod.get_rng_state(self.device_ctx)

    def _set_rng_state(self, state: torch.Tensor) -> None:
        if self.device_ctx.type == "cpu":
            torch.random.set_rng_state(state)
            return
        device_mod = torch.get_device_module(self.device_ctx)
        device_mod.set_rng_state(state, self.device_ctx)

    def _replay_rng_seed_buffer(self, count: int) -> torch.Tensor:
        assert self._initial_rng_state is not None
        current_state = self._get_rng_state().clone()
        self._set_rng_state(self._initial_rng_state)
        try:
            seeds = inductor_prims.seeds(count, self.device_ctx)
            next_state = self._get_rng_state().clone()
        except Exception:
            self._set_rng_state(current_state)
            raise
        self._set_rng_state(next_state)
        return seeds


def _use_native_generator(generator: object) -> bool:
    """Identify draws that cannot interfere with the replayed default."""
    if not isinstance(generator, torch.Generator):
        return False
    if not RefModeContext.has_current():
        return True
    replayed = RefModeContext.current().device_ctx
    if generator.device.type != replayed.type:
        # Native dispatch checks the actual destination against the
        # generator, including explicit devices other than the kernel's.
        return True
    if replayed.type == "cpu":
        return generator is not torch.default_generator
    module = torch.get_device_module(replayed)
    defaults = getattr(module, "default_generators", None)
    if defaults is not None:
        index = (
            replayed.index if replayed.index is not None else module.current_device()
        )
        if generator is defaults[index]:
            return False
    # A distinct CUDA generator may still share the default's state
    # through graphsafe_get_state or graphsafe_set_state. Replaying the
    # seeds after such a draw would silently undo its advancement.
    raise NotImplementedError(
        "Eager reference mode requires the kernel device's default "
        "accelerator generator for seed replay"
    )


# PyTorch's argument parser converts Python scalar types after dispatch
# to __torch_function__ (toScalarType in python_arg_parser.h).
_PYTHON_SCALAR_DTYPES = {
    float: torch.float64,
    int: torch.int64,
    bool: torch.bool,
    complex: torch.complex128,
}


def _check_random_output(out: torch.Tensor, kwargs: dict[str, object]) -> None:
    """Mirror PyTorch's check_out_type_matches before consuming a seed."""
    for key in ("dtype", "layout"):
        requested = kwargs.get(key)
        if requested is not None and requested != getattr(out, key):
            raise RuntimeError(
                f"{key} {requested} does not match {key} of out parameter"
            )
    device = cast("DeviceLikeType | None", kwargs.get("device"))
    if device is not None and torch.device(device).type != out.device.type:
        raise RuntimeError("device type does not match device type of out parameter")


_DIV_WITH_ROUNDING_MODE = {
    torch.div,
    torch.divide,
    torch.Tensor.div,
    torch.Tensor.div_,
    torch.Tensor.divide,
    torch.Tensor.divide_,
}

_REMAINDER = {
    torch.remainder,
    torch.Tensor.remainder,
    torch.Tensor.remainder_,
    torch.Tensor.__mod__,
    torch.Tensor.__rmod__,
    torch.Tensor.__imod__,
}


def _uint64_divmod(
    func: Callable[..., object],
    lhs: torch.Tensor | int,
    rhs: torch.Tensor | int,
) -> torch.Tensor:
    """Unsigned division with signed int64 kernels, including the high bit."""
    if func in (torch.Tensor.__rfloordiv__, torch.Tensor.__rmod__):
        lhs, rhs = rhs, lhs
    tensor = lhs if isinstance(lhs, torch.Tensor) else rhs
    assert isinstance(tensor, torch.Tensor)
    sign = -(1 << 63)

    def bits(value: torch.Tensor | int) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.view(torch.int64)
        signed = (value - sign) % (1 << 64) + sign
        return torch.tensor(signed, dtype=torch.int64, device=tensor.device)

    a, b = bits(lhs), bits(rhs)
    # For a low divisor, double the quotient of half the dividend.
    # For a high divisor start at zero. Both estimates are at most
    # one short. Compare the unsigned remainder by flipping sign bits.
    half = (a >> 1) & ((1 << 63) - 1)
    q = torch.where(b < 0, 0, (half // b) << 1)
    r = a - q * b
    carry = (r ^ sign) >= (b ^ sign)
    if func in _REMAINDER:
        return torch.where(carry, r - b, r).view(torch.uint64)
    return (q + carry).view(torch.uint64)


_UNSIGNED_DIVMOD = (
    _DIV_WITH_ROUNDING_MODE
    | _REMAINDER
    | {
        torch.floor_divide,
        torch.Tensor.floor_divide,
        torch.Tensor.floor_divide_,
        torch.Tensor.__floordiv__,
        torch.Tensor.__rfloordiv__,
        torch.Tensor.__ifloordiv__,
    }
)

_REVERSE_DIVISION = {
    torch.Tensor.__rfloordiv__,
    torch.Tensor.__rmod__,
    torch.Tensor.__rtruediv__,
}
_COMPOUND_DIVISION = {torch.addcdiv, torch.Tensor.addcdiv, torch.Tensor.addcdiv_}
_INTEGER_DIVISION = _UNSIGNED_DIVMOD | {
    torch.fmod,
    torch.Tensor.fmod,
    torch.Tensor.fmod_,
}
_DIVISION = (
    _COMPOUND_DIVISION
    | _INTEGER_DIVISION
    | _REVERSE_DIVISION
    | {
        torch.true_divide,
        torch.Tensor.true_divide,
        torch.Tensor.true_divide_,
        torch.Tensor.__truediv__,
        torch.Tensor.__itruediv__,
    }
)


_ADD_SUB = {
    torch.add,
    torch.sub,
    torch.rsub,
    torch.subtract,
    torch.Tensor.__add__,
    torch.Tensor.__radd__,
    torch.Tensor.add,
    torch.Tensor.__iadd__,
    torch.Tensor.add_,
    torch.Tensor.__sub__,
    torch.Tensor.__rsub__,
    torch.Tensor.sub,
    torch.Tensor.__isub__,
    torch.Tensor.sub_,
    torch.Tensor.subtract,
    torch.Tensor.subtract_,
}
_UNSIGNED_ARITHMETIC = _UNSIGNED_DIVMOD | _ADD_SUB
_ATEN_ADD_SUB = {
    torch.ops.aten.add.Tensor,
    torch.ops.aten.add.Scalar,
    torch.ops.aten.sub.Tensor,
    torch.ops.aten.sub.Scalar,
}


# Use the same layout for tensor methods, torch functions and their
# functional wrappers. Scans and normalizations read across the axis too,
# but keep it in their output.
_AXISWISE = {
    "argsort",
    "cummax",
    "cummin",
    "cumprod",
    "cumsum",
    "log_softmax",
    "logcumsumexp",
    "softmax",
    "softmin",
    "sort",
    "special_log_softmax",
    "special_softmax",
}
_REDUCTIONS = _AXISWISE | {
    "all",
    "amax",
    "amin",
    "aminmax",
    "any",
    "argmax",
    "argmin",
    "count_nonzero",
    "kthvalue",
    "linalg_norm",
    "linalg_vector_norm",
    "logsumexp",
    "max",
    "mean",
    "median",
    "min",
    "mode",
    "nanmean",
    "nanmedian",
    "nanquantile",
    "nansum",
    "norm",
    "prod",
    "quantile",
    "special_logsumexp",
    "std",
    "std_mean",
    "sum",
    "topk",
    "var",
    "var_mean",
}
_PRODUCTS = {
    torch.mul,
    torch.multiply,
    torch.Tensor.mul,
    torch.Tensor.multiply,
    torch.Tensor.__mul__,
    torch.Tensor.__rmul__,
    torch.Tensor.__imul__,
    torch.Tensor.mul_,
    torch.Tensor.multiply_,
}

# These operations also act on a factory's hidden physical lanes.
_FACTORY_TRANSFORMS = {
    "clone",
    "contiguous",
    "detach",
    "to",
    "type_as",
    "bool",
    "byte",
    "char",
    "double",
    "float",
    "half",
    "bfloat16",
    "int",
    "long",
    "short",
    "copy_",
    "fill_",
    "zero_",
    "view",
    "reshape",
    "flatten",
    "squeeze",
    "unsqueeze",
    "permute",
    "transpose",
    "t",
    "T",
    "H",
    "mT",
    "mH",
    "adjoint",
    "swapaxes",
    "swapdims",
    "movedim",
    "moveaxis",
    "select",
    "narrow",
}
_LIKE_FACTORIES = {torch.ones_like, torch.zeros_like, torch.full_like, torch.empty_like}
_SIZE_FACTORIES = {torch.zeros, torch.ones, torch.full, torch.empty}


@functools.cache
def _pointwise(name: str) -> bool:
    """Recognize compound pointwise calls before PyTorch broadcasts them.

    The Python method and its in-place form need the same alignment. ATen
    tags the functional overloads, but not all aliases and magic methods.
    """
    if name.startswith("__"):
        return name in (
            "__eq__",
            "__ne__",
            "__le__",
            "__lt__",
            "__ge__",
            "__gt__",
            "__and__",
            "__or__",
            "__xor__",
            "__lshift__",
            "__rshift__",
            "__iand__",
            "__ior__",
            "__ixor__",
            "__ilshift__",
            "__irshift__",
        )
    packet = getattr(torch.ops.aten, name.removesuffix("_"), None)
    return isinstance(packet, torch._ops.OpOverloadPacket) and any(
        torch.Tag.pointwise in getattr(packet, overload).tags
        for overload in packet.overloads()
    )


# Include aliases, reflected operators, fills and bit shifts.
_BLOCK_OPERAND_NAMES = {op.__name__ for op in _ADD_SUB | _PRODUCTS | _DIVISION} | {
    "__rand__",
    "__ror__",
    "__rxor__",
    "__rlshift__",
    "__rrshift__",
    "__rpow__",
    "less",
    "less_equal",
    "greater",
    "greater_equal",
    "not_equal",
    "isclose",
    "fill",
    "full",
    "full_like",
    "new_full",
}


@functools.cache
def _uses_block_operands(name: str) -> bool:
    """Pointwise data operands and fill values use the block width."""
    # An explicit ATen overload (e.g. floor_divide.Scalar) has the same
    # operands as its Python spelling. A scalar in min or max is a reduction
    # dimension, even though their binary overloads are tagged pointwise.
    name = name.partition(".")[0]
    if name in _REDUCTIONS:
        return False
    return (
        name in _BLOCK_OPERAND_NAMES
        or name.removesuffix("_") in _BLOCK_OPERAND_NAMES
        or _pointwise(name)
        or name.startswith("special_")
        and _pointwise(name.removeprefix("special_"))
    )


class _Axis(enum.IntEnum):
    # All origins share the tile's reduction mask. Only an explicit
    # block width retains its physical lanes for scans and indexing.
    BLOCK = 1
    FACTORY = 2  # torch factories size a view in block units.
    LOCAL = 3  # hl.full and *_like inherit the live shape for literal views.
    # A product keeps the native broadcast of a single live load for
    # uses after the loop. Within the tile its extra lanes are still masked.
    BROADCAST = 4
    LOAD = 5
    # A load combined with a factory or split out of a merged dimension
    # has physical padding, which can still contain a masked zero divisor.
    MIXED = 6

    @property
    def may_be_short(self) -> bool:
        return self > _Axis.BLOCK

    @property
    def from_load(self) -> bool:
        return self in (_Axis.BROADCAST, _Axis.LOAD, _Axis.MIXED)

    @property
    def from_factory(self) -> bool:
        return self in (_Axis.FACTORY, _Axis.LOCAL, _Axis.MIXED)


class _Fold(typing.NamedTuple):
    """A tile axis inside a merged view dimension. The inner count
    in block units identifies its position even when other axes clip.

    A recorded fold has full storage. Pointwise operations and compiled
    sums see the physical width, including padding. Statistics use the
    live elements in reference mode (see the padded mean in KNOWN_GAPS.md).
    Only intermediate layouts used to resize a tensor can be short.
    """

    axis: int
    inner: int
    short: bool


class _TileSize(int):
    """A size returned by a tensor with a tile axis, possibly folded."""

    # Let the tile on the right handle index offsets before int can
    # consume its live length.
    def __add__(self, other: int) -> int:
        from ..language.ref_tile import RefTile

        if isinstance(other, RefTile):
            return NotImplemented
        return int.__add__(self, other)

    def __sub__(self, other: int) -> int:
        from ..language.ref_tile import RefTile

        if isinstance(other, RefTile):
            return NotImplemented
        return int.__sub__(self, other)

    def __floordiv__(self, other: int) -> int:
        from ..language.ref_tile import RefTile
        from ..language.ref_tile import _BlockSize

        # Divide in block units when paired with a tile or explicit
        # width. Ordinary shape arithmetic still uses the visible length.
        if isinstance(other, (RefTile, _BlockSize)):
            return int(cast("int", _factory_size(self))) // other
        return int.__floordiv__(self, other)


class _LiveSize(_TileSize):
    """A live dimension returned by size() or shape. Its identity belongs
    to one iteration, distinct from equal literals and other tile axes.
    """


class _FoldedSize(_TileSize):
    """A physical width whose components can become tile axes again."""

    def __init__(self, size: int) -> None:
        self.origins: list[tuple[_LiveSize, int]] = []
        self.physical = size


class _PackedView:
    """Two layouts of a tensor with padding between live rows.

    No stride can flatten just the live columns of a padded matrix. Keep
    the native load layout for live views and the entire block for views
    that expose the padding. Mirror writes between the two live regions,
    leaving the padding (including any earlier writes to it) alone.
    """

    def __init__(self, live: torch.Tensor, region: torch.Tensor) -> None:
        self.live = live
        self.region = region

    def update(self, written: torch.Tensor) -> None:
        if written.untyped_storage() is self.live.untyped_storage():
            self.region.copy_(self.live)
        else:
            self.live.copy_(self.region)


class _TileTail:
    """Origins of axes in one iteration of a partial tile.

    A load exposes the live shape, a range over tile.block_size is full,
    and their product can have full storage with only a live prefix. A literal
    width or an accumulator from outside the loop has no such association.
    A separate table per iteration keeps masks local to the enclosing loop.
    """

    def __init__(self, tile: RefTile) -> None:
        self.tile = tile
        self.live = _LiveSize(tile._live_size)
        self.block = tile._block_size
        self.values: WeakIdKeyDictionary = WeakIdKeyDictionary()
        self.blocks: WeakIdKeyDictionary = WeakIdKeyDictionary()

    def layout(self, value: object) -> tuple[dict[int, _Axis], dict[_Fold, _Axis]]:
        if type(value) is torch.Tensor and value in self.values:
            # A write through any view changes the version of every
            # alias, but does not move the tile axes. The layout belongs
            # to the shape, including on tensors without version counters.
            shape, axes, folds = self.values[value]
            if value.shape == shape:
                return axes, folds
        return {}, {}

    def axes(self, value: object) -> dict[int, _Axis]:
        return self.layout(value)[0]

    def folds(self, value: object) -> dict[_Fold, _Axis]:
        return self.layout(value)[1]

    def record(self, value: torch.Tensor, axis: int, kind: _Axis) -> None:
        if axis >= value.ndim or value.size(axis) not in (self.live, self.block):
            return
        axes, folds = self.layout(value)
        axes[axis] = max(axes.get(axis, kind), kind)
        self.values[value] = (value.shape, axes, folds)

    def record_fold(self, value: torch.Tensor, fold: _Fold, kind: _Axis) -> None:
        axes, folds = self.layout(value)
        folds[fold] = max(folds.get(fold, kind), kind)
        self.values[value] = (value.shape, axes, folds)


def _fold_strides(
    folds: list[tuple[_TileTail, _Fold]], short: set[_Fold]
) -> Iterator[tuple[_TileTail, _Fold, int]]:
    """Walk a merged dimension from the inside out. A fold's inner
    count is in physical lanes. Adjust for every inner axis that will
    be short, including those already clipped in both operands.
    """
    # Coincident tile dimensions share the shortest live prefix.
    unique = {fold: tail for tail, fold in sorted(folds, key=lambda p: -p[0].live)}
    for axis in {f.axis for f in unique}:
        parts = sorted((f for f in unique if f.axis == axis), key=lambda f: f.inner)
        # For example, adding a flattened tile to its flattened transpose
        # can put the same tile in overlapping positions. There is no common
        # live reshape in that case. Keep the physical dimension intact.
        if any(
            a in short and b.inner % (a.inner * unique[a].block)
            for a, b in itertools.pairwise(parts)
        ):
            continue
        live = block = 1
        for fold in parts:
            tail = unique[fold]
            yield tail, fold, fold.inner * live // block
            if fold in short:
                live *= tail.live
                block *= tail.block


def _resize_folded_axes(
    value: torch.Tensor,
    folds: list[tuple[_TileTail, _Fold]],
    *,
    short: set[_Fold] | None = None,
    fill: float = 0,
) -> torch.Tensor:
    """Clip all folds by default, or match a target's set of short axes."""
    if short is None:
        short = {f for _, f in folds}
    for tail, fold, inner in _fold_strides(folds, short):
        if fold.short == (fold in short):
            continue
        axis = fold.axis
        width = tail.live if fold.short else tail.block
        parts = value.unflatten(axis, (-1, width, inner))
        if fold.short:
            shape = list(parts.shape)
            shape[axis + 1] = tail.block - tail.live
            parts = torch.cat((parts, parts.new_full(shape, fill)), dim=axis + 1)
        else:
            parts = parts.narrow(axis + 1, 0, tail.live)
        value = parts.flatten(axis, axis + 2)
    return value


def _mask_folded_axes(
    value: torch.Tensor,
    folds: list[tuple[_TileTail, _Fold]],
    *,
    fill: float,
    only_zeros: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    """Fill the physical padding, preserving the layout of short axes."""
    short = {f for _, f in folds if f.short}
    if not inplace and any(not f.short for _, f in folds):
        value = value.clone()
    for tail, fold, inner in _fold_strides(folds, short):
        if fold.short:
            continue
        parts = value.unflatten(fold.axis, (-1, tail.block, inner))
        padding = parts.narrow(fold.axis + 1, tail.live, tail.block - tail.live)
        if only_zeros:
            from ..language.atomic_ops import _UNSIGNED_BITS

            # Wide unsigned tensors lack masked_fill_. Zero
            # and one have the same bits in the signed view.
            if padding.dtype in _UNSIGNED_BITS:
                padding = padding.view(_UNSIGNED_BITS[padding.dtype])
            padding.masked_fill_(padding == 0, fill)
        else:
            padding.fill_(fill)
    return value


class _ReductionLayout:
    """Tile axes read by a torch reduction or one component of hl.reduce."""

    def __init__(self, value: torch.Tensor, reduced: set[int], *, op: str = "") -> None:
        self.rank = value.ndim
        self.reduced = reduced
        self.axiswise = op in _AXISWISE
        self.full_block = op.startswith("cum") or op in (
            "logcumsumexp",
            "argsort",
            "sort",
        )
        self.axes: list[tuple[_TileTail, int, _Axis]] = []
        self.folds: list[tuple[_TileTail, _Fold, _Axis]] = []
        for tail in RefModeContext.current().func_mode.tile_tails:
            axes, folds = tail.layout(value)
            self.axes.extend((tail, i, kind) for i, kind in axes.items())
            self.folds.extend((tail, f, kind) for f, kind in folds.items())

    def live_input(self, value: torch.Tensor, *, clip_folds: bool) -> torch.Tensor:
        cuts: dict[int, int] = {}
        for tail, axis, kind in self.axes:
            if (
                axis in self.reduced
                and value.size(axis) == tail.block
                and (kind.may_be_short or not self.full_block)
            ):
                cuts[axis] = min(cuts.get(axis, tail.live), tail.live)
        if cuts:
            value = value[tuple(slice(cuts.get(i)) for i in range(self.rank))]
        if clip_folds and self.folds:
            folds = [(tail, f) for tail, f, _ in self.folds if f.axis in self.reduced]
            value = _resize_folded_axes(value, folds)
        return value

    def surviving_padding(self, value: torch.Tensor) -> list[tuple[_TileTail, _Fold]]:
        """Physical rows that contain no live reduction inputs."""
        if self.axiswise or len(self.reduced) == self.rank:
            return []
        # A reduction of a static singleton lowers to a view. A tile
        # clipped to a single live lane still has a reduction mask.
        if all(value.size(axis) == 1 for axis in self.reduced) and not any(
            axis in self.reduced for _, axis, _ in self.axes
        ):
            return []
        return [
            (tail, _Fold(axis, 1, False))
            for tail, axis, _ in self.axes
            if axis not in self.reduced and value.size(axis) == tail.block
        ]

    def with_other(
        self, value: torch.Tensor, other: float, align: set[int]
    ) -> torch.Tensor:
        """Include every masked lane in hl.reduce with its per-input fill.

        The fill need not be an identity. A short load must contribute
        the same lanes as a block-wide product. On non-reduced axes only
        expand when needed to match the widths of tuple inputs.
        """
        if self.folds:
            block = _factory_block(value, RefModeContext.current().func_mode.tile_tails)
            # Only merged dimensions read the padding as data. Preserve
            # every other live length for the ordinary fill logic below.
            if any(block.size(f.axis) != value.size(f.axis) for _, f, _ in self.folds):
                for _, axis, _ in self.axes:
                    block = block.narrow(axis, 0, value.size(axis))
                value = block
        masked = self.reduced | align
        folds = [
            (tail, _Fold(axis, 1, value.size(axis) == tail.live))
            for tail, axis, _ in self.axes
            if axis in masked
        ]
        # A merged dimension has no tile mask in compiled reductions.
        # Its padding is data, including any arithmetic applied to it.
        if not folds:
            return value
        value = _mask_folded_axes(value, folds, fill=other)
        return _resize_folded_axes(value, folds, short=set(), fill=other)

    def kept_axes(self, output: torch.Tensor, leading: int) -> list[int]:
        # The result rank tells us whether keepdim was requested, even
        # when the positional argument moves between torch overloads.
        return [-1] * leading + [
            i
            for i in range(self.rank)
            if output.ndim == self.rank + leading or i not in self.reduced
        ]

    def record(self, output: torch.Tensor, leading: int = 0) -> None:
        kept = self.kept_axes(output, leading)
        for tail, axis, kind in self.axes:
            if axis not in self.reduced or self.axiswise:
                dest = kept.index(axis)
                if output.size(dest) == tail.live:
                    kind = max(kind, _Axis.FACTORY)
                tail.record(output, dest, kind)
        for tail, fold, kind in self.folds:
            if fold.axis not in self.reduced or self.axiswise:
                dest = kept.index(fold.axis)
                tail.record_fold(output, fold._replace(axis=dest), kind)


def _reduction_padding(op: str, dtype: torch.dtype, first: bool) -> float:
    """Value of a completely masked row, including multi-output reductions."""
    if op == "aminmax":
        op = "min" if first else "max"
    elif not first:
        # The index of a row of identical extrema is zero.
        return 0
    if op in ("min", "max", "amin", "amax"):
        from torch._inductor.ir import Reduction

        identity = Reduction.default_accumulator(op.removeprefix("a"), dtype)
        assert isinstance(identity, (float, int))
        return identity
    if op in ("logsumexp", "special_logsumexp"):
        return -math.inf
    return int(op in ("prod", "all"))


def _tile_dim(dim: object) -> object:
    if isinstance(dim, _LiveSize):
        for tail in RefModeContext.current().func_mode.tile_tails:
            if dim is tail.live:
                return tail.tile
    return dim


def _factory_size(size: object) -> object:
    """Allocate every lane, including those a tile masks at a reduction.

    A copy or an update through a view can give the padding different
    values in each lane. Keep those values in the tensor itself.
    """
    from ..language.ref_tile import RefTile

    if isinstance(size, (list, tuple)):
        return [_factory_size(dim) for dim in size]
    if isinstance(size, _FoldedSize) and size != size.physical:
        context = getattr(ref_mode_tls, "context", None)
        if context is not None and any(
            live is t.live
            for live, _ in size.origins
            for t in context.func_mode.tile_tails
        ):
            return size.physical
    size = _tile_dim(size)
    if isinstance(size, RefTile):
        return size._block_size
    return size


def record_tile_shape(
    value: torch.Tensor,
    shape: object,
    kind: _Axis = _Axis.LOCAL,
    *,
    factory: bool = False,
) -> torch.Tensor:
    context = getattr(ref_mode_tls, "context", None)
    if context is not None and context.func_mode.tile_tails:
        if not isinstance(shape, (list, tuple)):
            shape = (shape,)
        for tail in context.func_mode.tile_tails:
            for axis, dim in enumerate(shape):
                if dim is tail.tile or dim is tail.live:
                    tail.record(value, axis, kind)
                elif isinstance(dim, _FoldedSize):
                    for live, inner in dim.origins:
                        if live is tail.live:
                            tail.record_fold(value, _Fold(axis, inner, False), kind)
                elif tail.tile._owns_width(dim) and dim == tail.block:
                    tail.record(value, axis, _Axis.BLOCK)
        if factory:
            return _factory_view(value, [], requested=shape)
    return value


def _factory_view(
    block: torch.Tensor,
    operands: list[torch.Tensor],
    *,
    hidden: set[int] | None = None,
    compact: torch.Tensor | None = None,
    requested: tuple[Any, ...] | list[Any] = (),
) -> torch.Tensor:
    """Keep the live shape for ordinary eager consumers (e.g. a dot's
    accumulator), with the whole block available to pointwise operations
    and independent stores. Use a direct view unless padding would
    introduce gaps in the native load or result.
    """
    mode = RefModeContext.current().func_mode
    tails = mode.tile_tails
    value = block

    def exposed(axis: int) -> bool:
        # Pointwise operands align from the right. A full-width operand
        # exposes the physical lanes even if another input is compact.
        dim = axis - block.ndim
        return any(t.ndim >= -dim and t.size(dim) == block.size(axis) for t in operands)

    folded: dict[_Fold, _TileTail] = {}
    for tail in tails:
        axes, folds = tail.layout(block)
        for axis, kind in axes.items():
            if not kind.from_factory or value.size(axis) != tail.block:
                continue
            if hidden is not None and axis not in hidden:
                continue
            if exposed(axis):
                continue
            value = value.narrow(axis, 0, tail.live)
        for f in folds:
            size = requested[f.axis] if f.axis < len(requested) else None
            if (
                (operands and not exposed(f.axis))
                or (hidden is not None and f.axis in hidden)
                or (isinstance(size, _FoldedSize) and size != block.size(f.axis))
            ):
                folded[f] = tail
    if folded:
        value = mode._clip_folds(value, folded)
    elif value is not block:
        if (
            not value.is_contiguous()
            and not is_non_overlapping_and_dense_or_false(value)
            and is_non_overlapping_and_dense_or_false(block)
        ):
            value = mode._pack_live(value, compact)
    if value is not block:
        _record_block(value, block, tails)
    return value


def _record_block(
    value: torch.Tensor, block: torch.Tensor, tails: list[_TileTail]
) -> None:
    for tail in tails:
        axes, folds = tail.layout(block)
        if axes or folds:
            tail.values[value] = (value.shape, axes.copy(), folds.copy())
            tail.blocks[value] = block


def _factory_block(value: torch.Tensor, tails: list[_TileTail]) -> torch.Tensor:
    for tail in tails:
        if value in tail.blocks and any(tail.layout(value)):
            return tail.blocks[value]
    return value


def _index_axes(
    tensor: torch.Tensor | None, indices: list[object]
) -> list[list[tuple[object, int]]]:
    """For each result dimension, the input and axis that supplied it.

    Count a broadcast group once, aligned from the right. Slices and
    unindexed trailing dimensions retain the corresponding source axes.
    None inserts an axis with no source. For independent index tensors
    discard only the singleton axes that the compiler also drops.
    """
    from ..language.ref_tile import RefTile

    positions = _integer_index_tensors(indices)
    tensors = {i: cast("torch.Tensor", indices[i]) for i in positions}
    masks = {
        i: n for i, idx in enumerate(indices) if (n := _mask_rank(idx)) is not None
    }
    rank = max((idx.ndim for idx in tensors.values()), default=0)
    group: list[list[tuple[object, int]]] = []
    if (
        masks
        and tensors
        and all(isinstance(indices[i], bool) for i in masks)
        and all(t.ndim == 1 for t in tensors.values())
    ):
        # A Python bool can accompany the meshgrid in cartesian_indices.
        group = [[(t, 0)] for t in tensors.values()]
    elif masks or (
        rank > 1
        and (
            positions[-1] - positions[0] + 1 == len(positions)
            or _pair_matrix_indices(indices)
        )
    ):
        # PyTorch broadcasts masks together with integer indices. Even
        # a scalar bool contributes one result axis, but consumes none.
        group = [[] for _ in range(max(1, rank))]
        for t in tensors.values():
            for axis in range(t.ndim):
                group[axis - t.ndim].append((t, axis))
    result: list[list[tuple[object, int]]] = []
    source_dim = 0
    group_start = None
    missing = (
        0
        if tensor is None
        else tensor.ndim
        - sum(
            masks.get(i, 1)
            for i, idx in enumerate(indices)
            if idx is not None and idx is not Ellipsis
        )
    )
    for i, idx in enumerate(indices):
        if idx is None:
            result.append([])
            continue
        if idx is Ellipsis:
            result.extend([[(tensor, source_dim + j)] for j in range(missing)])
            source_dim += missing
            continue
        if isinstance(idx, RefTile):
            result.append([(idx, 0)])
        elif isinstance(idx, slice):
            result.append([(tensor, source_dim)] if idx == slice(None) else [])
        elif group and (i in masks or i in tensors):
            # A scalar integer is a basic index alongside a mask.
            if masks and i in tensors and not tensors[i].ndim:
                source_dim += 1
                continue
            if group_start is None:
                group_start = len(result)
            elif masks and group_start != len(result):
                # PyTorch moves separated advanced indices to the front.
                group_start = 0
        elif i in tensors:
            t = tensors[i]
            result.extend([[(t, axis)] for axis in _independent_axes(t)])
        source_dim += masks.get(i, 1)
    if group_start is not None:
        result[group_start:group_start] = group
    if tensor is not None:
        result.extend([[(tensor, j)] for j in range(source_dim, tensor.ndim)])
    return result


def record_tile_load(
    value: torch.Tensor,
    indices: list[object],
    source: torch.Tensor | None = None,
    *,
    copy_view: bool = False,
) -> torch.Tensor:
    """Carry tile axes through direct and indirect loads and basic views."""
    context = getattr(ref_mode_tls, "context", None)
    if context is None or not context.func_mode.tile_tails:
        return device_load(value) if copy_view else value

    marks: list[tuple[_TileTail, int, _Axis]] = []
    merged: list[tuple[_TileTail, _Fold, _Axis]] = []
    for dim, origins in enumerate(_index_axes(source, indices)):
        if dim >= value.ndim:
            break
        for tail in context.func_mode.tile_tails:
            for obj, axis in origins:
                if obj is tail.tile:
                    marks.append((tail, dim, _Axis.LOAD))
                    continue
                if type(obj) is not torch.Tensor:
                    continue
                axes, folds = tail.layout(obj)
                if axis in axes:
                    marks.append((tail, dim, axes[axis]))
                for fold, kind in folds.items():
                    if fold.axis == axis and value.size(dim) == obj.size(axis):
                        merged.append((tail, fold._replace(axis=dim), kind))

    # A multidimensional load can merge a tile with another axis. Allocate
    # its masked zeros before arithmetic or views, so even aliases created
    # before a flatten share the padding. Keep vectors compact for native
    # singleton products, and never pad the indices used to access memory.
    hidden: dict[int, int] = {}
    if source is not None and indices and value.ndim > 1:
        for tail, axis, kind in marks:
            if kind.may_be_short and value.size(axis) == tail.live:
                hidden[axis] = tail.block
    compact = None
    if hidden:
        shape = list(value.shape)
        for axis, width in hidden.items():
            shape[axis] = width
        # Preserve the memory order of a transposed load, even when
        # padding changes its strides. hl.load may already own its copy.
        if not copy_view or not value.is_contiguous():
            compact = device_load(value) if copy_view else value
        if compact is not None and not compact.is_contiguous():
            order = sorted(range(value.ndim), key=compact.stride, reverse=True)
            block = value.new_zeros([shape[d] for d in order]).permute(
                [order.index(d) for d in range(value.ndim)]
            )
        else:
            block = value.new_zeros(shape)
        block[tuple(slice(n) for n in value.shape)].copy_(value)
    else:
        block = device_load(value) if copy_view else value
    for tail, axis, kind in marks:
        tail.record(block, axis, _Axis.LOCAL if axis in hidden else kind)
    for tail, fold, kind in merged:
        tail.record_fold(block, fold, kind)
    if not hidden:
        return block
    live = _factory_view(block, [], hidden=set(hidden), compact=compact)
    if is_device_load(value) or (
        copy_view and (value._is_view() or value.is_inference())
    ):
        setattr(live, _DEVICE_LOAD_ATTR, True)
    return live


def live_indices(indices: list[Any]) -> list[Any]:
    """Keep padding in a pointwise result from becoming a memory access.

    E.g. idx[t] + lane can have full storage, but only the live offsets
    from idx[t] may address memory. Preserve the axis of a single offset
    through the subsequent index layout calculation.
    """
    context = getattr(ref_mode_tls, "context", None)
    if context is None or not context.func_mode.tile_tails:
        return indices
    result = list(indices)
    for i in _integer_index_tensors(indices):
        original = value = indices[i]
        for tail in context.func_mode.tile_tails:
            for axis, kind in tail.axes(original).items():
                if kind.may_be_short and value.size(axis) > tail.live:
                    value = value.narrow(axis, 0, tail.live)
        if value is not original:
            result[i] = record_tile_load(value, [], original)
    return result


def live_operand(
    value: torch.Tensor,
    tensor: torch.Tensor,
    indices: list[object],
    *,
    mask: bool = False,
) -> torch.Tensor:
    """Match a block-sized mask or store value to a short access.

    Bare tiles identify their own block. For an indirect store, require
    the value and index to share a tile so a genuinely oversized operand
    still raises. Masks may cover the whole block, as on a direct load.
    """
    context = getattr(ref_mode_tls, "context", None)
    if context is None or not context.func_mode.tile_tails:
        return value
    axes = _index_axes(tensor, indices)
    result = _factory_block(value, context.func_mode.tile_tails)
    if result is not value:
        # An independent block index may store lanes beyond the tile.
        # Other axes, including implicit broadcasts, stay at live size.
        for dim, size in enumerate(value.shape):
            dest = dim + len(axes) - value.ndim
            if result.size(dim) != size and not (
                dest >= 0
                and any(
                    type(obj) is torch.Tensor and obj.size(axis) == result.size(dim)
                    for obj, axis in axes[dest]
                )
            ):
                result = result.narrow(dim, 0, size)
        # The live elements of a folded axis may be interleaved with
        # padding. A prefix of the physical vector would include gaps.
        if result.shape == value.shape:
            result = value
    for dim, origins in enumerate(axes, value.ndim - len(axes)):
        if dim < 0:
            continue
        for tail in context.func_mode.tile_tails:
            if result.size(dim) != tail.block:
                continue
            if any(
                obj is tail.tile
                or (
                    type(obj) is torch.Tensor
                    and obj is not tensor
                    and tail.axes(obj).get(axis, _Axis.BLOCK).may_be_short
                    and (mask or dim in tail.axes(value))
                )
                for obj, axis in origins
            ):
                result = result.narrow(dim, 0, tail.live)
                break
    # A single live load can use PyTorch's native product broadcast
    # outside the loop. It still supplied zero to an independent store
    # in this iteration, before any subsequent arithmetic.
    padding = _broadcast_padding(value, result, context.func_mode.tile_tails)
    return _mask_folded_axes(result, padding, fill=0) if padding else result


def _broadcast_padding(
    value: torch.Tensor, result: torch.Tensor, tails: list[_TileTail]
) -> list[tuple[_TileTail, _Fold]]:
    padding: list[tuple[_TileTail, _Fold]] = []
    for tail in tails:
        if tail.live != 1:
            continue
        axes, folds = tail.layout(value)
        padding.extend(
            (tail, _Fold(axis, 1, False))
            for axis, kind in axes.items()
            if kind is _Axis.BROADCAST and result.size(axis) == tail.block
        )
        padding.extend(
            (tail, f) for f, kind in folds.items() if kind is _Axis.BROADCAST
        )
    return padding


class RefModeTorchFunctionMode(BaseTorchFunctionMode):
    """Torch function mode for Helion ref mode operations."""

    def __init__(self) -> None:
        super().__init__()
        self.tile_tails: list[_TileTail] = []
        # Retain each pair only while the kernel holds a compact alias.
        # In inference mode a view need not keep its base tensor alive.
        self._packed: WeakIdKeyDictionary = WeakIdKeyDictionary()
        self._storage_views: weakref.WeakValueDictionary[
            torch.UntypedStorage, _PackedView
        ] = weakref.WeakValueDictionary()
        # Map functions to their handlers
        self._func_handlers: dict[Callable[..., object], Callable[..., object]] = {
            torch.addmm: lambda args, kwargs: self._handle_mm_with_bias(
                args, kwargs, torch.mm, "addmm"
            ),
            torch.baddbmm: lambda args, kwargs: self._handle_mm_with_bias(
                args, kwargs, torch.bmm, "baddbmm"
            ),
            torch.rand: lambda args, kwargs: self._handle_implicit_random_factory(
                args, kwargs, normal=False
            ),
            torch.randn: lambda args, kwargs: self._handle_implicit_random_factory(
                args, kwargs, normal=True
            ),
            torch.rand_like: lambda args, kwargs: self._handle_implicit_random_like(
                args, kwargs, normal=False
            ),
            torch.randn_like: lambda args, kwargs: self._handle_implicit_random_like(
                args, kwargs, normal=True
            ),
            torch.Tensor.expand: lambda args, kwargs: self._handle_size_arg_method(
                args, kwargs, "expand"
            ),
            torch.Tensor.view: lambda args, kwargs: self._handle_size_arg_method(
                args, kwargs, "view"
            ),
            torch.Tensor.reshape: lambda args, kwargs: self._handle_size_arg_method(
                args, kwargs, "reshape"
            ),
            torch.reshape: lambda args, kwargs: self._handle_size_arg_method(
                args, kwargs, "reshape"
            ),
            # Factory functions with standard pattern
            **{
                func: lambda args, kwargs, f=func: self._handle_factory_func(
                    args, kwargs, f
                )
                for func in _SIZE_FACTORIES
            },
        }

        # Map method names to their handlers for tensor methods
        self._method_handlers: dict[str, Callable[..., object]] = {
            method: lambda args, kwargs, m=method: self._handle_factory_method(
                args, kwargs, m
            )
            for method in ["new_zeros", "new_ones", "new_full", "new_empty"]
        }

        # Initialize binary operation mappings
        self._setup_binary_ops_handling()

    def __torch_function__(
        self,
        func: Callable[..., object],
        types: list[type[object]],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        kwargs = kwargs or {}

        if self.tile_tails and func is torch.Tensor.repeat:
            args = tuple(_factory_size(arg) for arg in args)
            kwargs = {k: _factory_size(v) for k, v in kwargs.items()}
        elif self.tile_tails and func in (torch.roll, torch.Tensor.roll):
            # Only shifts are widths. An axis number stays a live scalar.
            if len(args) > 1:
                args = (args[0], _factory_size(args[1]), *args[2:])
            elif "shifts" in kwargs:
                kwargs = {**kwargs, "shifts": _factory_size(kwargs["shifts"])}
        elif (
            func in _ADD_SUB
            or func in _ATEN_ADD_SUB
            or self.tile_tails
            and _uses_block_operands(getattr(func, "__name__", ""))
        ):
            from ..language.ref_tile import RefTile

            values = (*args, *kwargs.values())
            # PyTorch rejects a bare Tile as alpha before dispatching to
            # Tile.__torch_function__. A size read from a tensor is valid.
            if func in _ATEN_ADD_SUB and any(isinstance(v, RefTile) for v in values):
                raise exc.IncorrectTileUsage(func)
            if func in _ADD_SUB and isinstance(kwargs.get("alpha"), RefTile):
                raise exc.IncorrectTileUsage(func)
            # Convert scalar operands only. In full((t,), t), the shape
            # still needs the original tile to mask a later reduction.
            sizes = (RefTile, _TileSize)
            if any(isinstance(v, sizes) for v in values):
                args = tuple(
                    _factory_size(v) if isinstance(v, sizes) else v for v in args
                )
                kwargs = {
                    k: _factory_size(v) if isinstance(v, sizes) else v
                    for k, v in kwargs.items()
                }

        if not self.tile_tails or not RefModeContext.current().in_device_code:
            return self._dispatch(func, types, args, kwargs)

        result = self._dispatch_tail(func, types, args, kwargs)
        if self._storage_views and type(result) is torch.Tensor:
            storage = result.untyped_storage()
            pair = self._storage_views.get(storage)
            if pair is not None and storage is pair.live.untyped_storage():
                self._packed[result] = pair
        return result

    def _pack_live(
        self,
        region: torch.Tensor,
        compact: torch.Tensor | None,
        shape: list[int] | None = None,
    ) -> torch.Tensor:
        storage = region.untyped_storage()
        pair = self._storage_views.get(storage)
        sizes = region.shape if shape is None else shape
        if pair is not None:
            # Splitting a fold may group several leading axes into one.
            # Require the same ordered storage locations, including gaps,
            # after regrouping. A reshape that copies fails is_set_to.
            if region.numel() == pair.region.numel():
                regrouped = region.reshape(pair.region.shape)
                if regrouped.squeeze().is_set_to(pair.region.squeeze()):
                    return pair.live.view(sizes)
            return region.reshape(sizes)
        if compact is None:
            compact = region.clone()
        result = compact.view(sizes)
        self._track_packed(result, compact, region)
        return result

    def _track_packed(
        self, result: torch.Tensor, compact: torch.Tensor, region: torch.Tensor
    ) -> None:
        pair = _PackedView(compact, region)
        self._storage_views[compact.untyped_storage()] = pair
        self._storage_views[region.untyped_storage()] = pair
        self._packed[result] = pair

    def _clip_folds(
        self,
        block: torch.Tensor,
        folds: dict[_Fold, _TileTail],
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Expose the live components without flattening across any gaps.

        Each split leaves the outer factors in the original dimension.
        Keep the strided region until all splits are done so a write can
        update all the physical rows, even with two merged tile axes.
        """
        shape = list(block.shape)
        region = block
        for axis in reversed(range(block.ndim)):
            inside = 1
            parts = sorted((f for f in folds if f.axis == axis), key=lambda f: f.inner)
            # As in _fold_strides, overlapping folds (e.g. flattening
            # a matrix and its transpose) have no shared live layout.
            if any(
                b.inner % (a.inner * folds[a].block)
                for a, b in itertools.pairwise(parts)
            ):
                continue
            for fold in parts:
                tail = folds[fold]
                region = region.unflatten(axis, (-1, tail.block, fold.inner // inside))
                region = region.narrow(axis + 1, 0, tail.live)
                shape[axis] = shape[axis] // tail.block * tail.live
                inside = fold.inner * tail.block
        if out is not None:
            # A view with out as its base would keep the weak key alive.
            self._track_packed(out, out.detach().view(region.shape), region)
            return out
        if region is block:
            return block
        if not is_non_overlapping_and_dense_or_false(region):
            return self._pack_live(region, None, shape)
        return region.view(shape)

    def _update_packed(self, target: object) -> None:
        if self._storage_views and type(target) is torch.Tensor:
            pair = self._storage_views.get(target.untyped_storage())
            if pair is not None:
                pair.update(target)

    def _align_folded(
        self,
        tensors: list[torch.Tensor],
        blocks: dict[int, torch.Tensor],
        target: object,
        *,
        stack_dim: int | None = None,
        cat_dim: int | None = None,
    ) -> None:
        """Match a plain live-sized operand to a compact fold.

        A prefix of the block includes gaps. Insert zeros at those gaps
        instead, leaving a real singleton free to broadcast. Keep a new
        backing only for a write, so out= never resizes a compact buffer.
        """
        widths = {
            (tail, f._replace(axis=f.axis - t.ndim)): t.size(f.axis)
            for t in tensors
            if id(t) in blocks
            for tail in self.tile_tails
            for f in tail.folds(t)
            if t.size(f.axis) != blocks[id(t)].size(f.axis)
        }
        if not widths:
            return
        for t in (*tensors, target):
            if type(t) is not torch.Tensor or id(t) in blocks:
                continue
            folds: dict[_Fold, _TileTail] = {}
            for (tail, f), width in widths.items():
                axis = t.ndim + f.axis
                if t is target:
                    if stack_dim is not None and axis <= stack_dim:
                        axis -= 1
                    if cat_dim == axis:
                        if not all(
                            f._replace(axis=axis) in tail.folds(blocks.get(id(v), v))
                            for v in tensors
                        ):
                            continue
                        width = sum(v.size(axis) for v in tensors)
                # Joins require matching axes even for a singleton.
                broadcast = width == 1 and stack_dim is None and cat_dim is None
                if axis >= 0 and t.size(axis) == width and not broadcast:
                    folds[f._replace(axis=axis)] = tail
            if not folds or (
                t is target and t.untyped_storage() in self._storage_views
            ):
                continue
            block = _resize_folded_axes(
                t,
                [(tail, f._replace(short=True)) for f, tail in folds.items()],
                short=set(),
            )
            for f, tail in folds.items():
                tail.record_fold(block, f, _Axis.MIXED)
            if t is target:
                self._clip_folds(block, folds, out=t)
                _record_block(t, block, self.tile_tails)
            blocks[id(t)] = block

    def _dispatch_tail(
        self,
        func: Callable[..., object],
        types: list[type[object]],
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> object:
        if func is torch.arange:
            result = cast("torch.Tensor", self._dispatch(func, types, args, kwargs))
            if len(args) >= 2:
                start, end = args[:2]
            elif "end" in kwargs:
                start, end = args[0] if args else kwargs.get("start", 0), kwargs["end"]
            else:
                start, end = 0, args[0]
            for tail in self.tile_tails:
                if (
                    tail.tile._owns_width(end)
                    and not tail.tile._owns_width(start)
                    and result.numel() == tail.block
                ):
                    tail.record(result, 0, _Axis.BLOCK)
            return result

        if func in (torch.stack, torch.cat, torch.concat, torch.concatenate):
            return self._join_tail(func, types, args, kwargs)

        out = kwargs.get("out")
        if func in _SIZE_FACTORIES and type(out) is torch.Tensor:
            # A tile, its live length and a folded size can all request
            # the physical lanes. Write to the matching backing block
            # without resizing the caller's visible output.
            shape = kwargs.get("size", args)
            if args and isinstance(args[0], (list, tuple)):
                shape = args[0]
            if isinstance(shape, (list, tuple)) and tuple(shape) == out.shape:
                block = _factory_block(out, self.tile_tails)
                physical = cast("list[int]", _factory_size(shape))
                if block is out and list(out.shape) != physical:
                    # A vector load initially has only its live elements.
                    # Supply the factory's padding without resizing out.
                    block = record_tile_shape(
                        out.new_empty(physical), shape, _Axis.FACTORY
                    )
                    folds = {f: t for t in self.tile_tails for f in t.folds(block)}
                    merged = {f.axis for f in folds}
                    region = block[
                        tuple(
                            slice(None) if i in merged else slice(n)
                            for i, n in enumerate(out.shape)
                        )
                    ]
                    self._clip_folds(region, folds, out=out)
                if block is not out and list(block.shape) == physical:
                    self._dispatch(func, types, args, {**kwargs, "out": block})
                    _record_block(out, block, self.tile_tails)
                    return out

        name = getattr(func, "__name__", "")
        if name == "__get__":
            name = cast("Any", func).__self__.__name__
            if name not in ("T", "H", "mT", "mH", "shape"):
                return self._dispatch(func, types, args, kwargs)
        if name in ("shape", "size") and args and type(args[0]) is torch.Tensor:
            result = self._dispatch(func, types, args, kwargs)
            if isinstance(result, torch.Size):
                return self._tile_shape(args[0], result)
            dim = args[1] if len(args) > 1 else kwargs.get("dim", kwargs.get("axis"))
            if isinstance(dim, int):
                return self._tile_shape(args[0], args[0].shape)[dim]
            return result
        if func is torch.Tensor.expand_as:
            other = args[1] if len(args) > 1 else kwargs.get("other")
            if type(other) is torch.Tensor:
                func, name = torch.Tensor.expand, "expand"
                args, kwargs = (args[0], self._tile_shape(other, other.shape)), {}
        elif func in (torch.Tensor.broadcast_to, torch.broadcast_to):
            if not args:
                key = next(k for k in ("input", "x", "a", "x1") if k in kwargs)
                args, kwargs = (kwargs[key], kwargs["size"]), {}
            func, name = torch.Tensor.expand, "expand"
        # new_* gets its axes from the requested shape, even when its
        # receiver has the same shape by coincidence.
        if name in self._method_handlers:
            return self._dispatch(func, types, args, kwargs)
        binary_extrema = name in ("min", "max") and (
            (len(args) > 1 and isinstance(args[1], torch.Tensor))
            or "other" in kwargs
            or "x2" in kwargs
        )
        if name in _REDUCTIONS and not binary_extrema:
            return self._reduce_tail(func, types, args, kwargs)

        # Capture operands before an out= write replaces the destination's
        # layout. An output buffer does not supply any input lanes.
        operands = [
            v
            for v in (*args, *(v for k, v in kwargs.items() if k != "out"))
            if type(v) is torch.Tensor
        ]
        if name == "__setitem__":
            result = self._dispatch(func, types, args, kwargs)
            self._update_packed(args[0])
            return result
        if not operands:
            return self._dispatch(func, types, args, kwargs)
        if name in ("numel", "nelement"):
            return self._tile_numel(operands[0])
        if name == "__getitem__":
            source, index = args
            if type(source) is torch.Tensor:
                block = _factory_block(source, self.tile_tails)
                indices: tuple[object, ...] = (
                    index if isinstance(index, tuple) else (index,)
                )
                if block is not source and all(
                    i is None
                    or i is Ellipsis
                    or type(i) is int
                    or isinstance(i, slice)
                    and i == slice(None)
                    for i in indices
                ):
                    # A subscript in device code reads a copy. Include
                    # padding on the axes left by a basic subscript.
                    loaded = self._handle_getitem((block, index), kwargs)
                    hidden = {
                        dest
                        for dest, origins in enumerate(
                            _index_axes(block, list(indices))
                        )
                        for _, axis in origins
                        if source.size(axis) != block.size(axis)
                    }
                    value = _factory_view(loaded, [], hidden=hidden)
                    if is_device_load(loaded):
                        setattr(value, _DEVICE_LOAD_ATTR, True)
                    return value
            return self._dispatch(func, types, args, kwargs)
        if func in _LIKE_FACTORIES:
            return self._factory_like(func, types, args, kwargs)
        if name in ("to", "type_as"):
            # A second tensor supplies options, never the output shape.
            operands = operands[:1]
        has_blocks = any(tail.blocks for tail in self.tile_tails)
        broadcast = len(operands) == 1 and any(
            tail.live == 1 and _Axis.BROADCAST in tail.axes(operands[0]).values()
            for tail in self.tile_tails
        )
        pointwise = (len(operands) > 1 or has_blocks or broadcast) and (
            binary_extrema
            or func in self._binary_ops
            or name in self._binary_op_names
            or func in _PRODUCTS
            or func in _DIVISION
            or func in _UNSIGNED_ARITHMETIC
            or func is torch.Tensor.copy_
            or _pointwise(name)
        )
        blocks: dict[int, torch.Tensor] = {}
        if has_blocks and (pointwise or name in _FACTORY_TRANSFORMS):
            # Run once on the backing tensors. In-place writes through
            # aliases then update the very same lanes, even in inference
            # mode, which has neither version counters nor tracked views.
            for operand in operands:
                block = _factory_block(operand, self.tile_tails)
                if block is not operand:
                    blocks[id(operand)] = block
            if type(out) is torch.Tensor and (
                blocks
                or any(tail.axes(t) for tail in self.tile_tails for t in operands)
            ):
                block = _factory_block(out, self.tile_tails)
                if block is not out:
                    blocks[id(out)] = block
            if blocks and pointwise and (len(operands) > 1 or out is not None):
                inplace = name.startswith("__i") or (
                    name.endswith("_") and not name.endswith("__")
                )
                self._align_folded(operands, blocks, operands[0] if inplace else out)

        if (
            not blocks
            and name != "expand"
            and not (
                name in ("view", "reshape")
                and any(t.folds(operands[0]) for t in self.tile_tails)
            )
        ):
            return self._dispatch_with_axes(
                func, types, args, kwargs, name, operands, pointwise
            )

        # A reshape needs both inputs to decide which element count
        # the requested sizes describe.
        replace = {} if name in ("view", "reshape") else blocks
        result = self._dispatch_with_axes(
            func,
            types,
            tuple(replace.get(id(v), v) for v in args),
            {k: replace.get(id(v), v) for k, v in kwargs.items()},
            name,
            [blocks.get(id(t), t) for t in operands],
            pointwise,
            visible=operands,
        )
        if type(result) is not torch.Tensor or result is out:
            return result
        for t in (*operands, out):
            if result is blocks.get(id(t)):
                return t
        hidden = None
        if not pointwise and name not in ("view", "reshape", "flatten"):
            source = operands[0]
            if (block := blocks.get(id(source))) is not None and any(
                tail.folds(source) for tail in self.tile_tails
            ):
                hidden = {
                    dest
                    for axis, dest in self._axis_map(
                        name, block, result, args, kwargs
                    ).items()
                    if source.size(axis) != block.size(axis)
                }
        value = _factory_view(result, operands if pointwise else [], hidden=hidden)
        # Reapply a view to the compact load when it retains the live
        # elements. PyTorch then supplies the original strides and aliasing.
        if not pointwise and len(operands) == 1 and id(operands[0]) in blocks:
            source = operands[0]
            block = blocks[id(source)]
            if (
                source.untyped_storage() is not block.untyped_storage()
                and result.untyped_storage() is block.untyped_storage()
            ):
                if name in ("view", "reshape", "flatten"):
                    if value.numel() != source.numel():
                        return value
                    live = getattr(source, "view" if name == "view" else "reshape")(
                        value.shape
                    )
                else:
                    live = cast("Callable[..., torch.Tensor]", func)(*args, **kwargs)
                if live.shape == value.shape:
                    if result is not value:
                        _record_block(live, result, self.tile_tails)
                    return live
        return value

    def _tile_numel(self, source: torch.Tensor) -> int:
        """Keep the live count for views and the merged block width for factories."""
        count = source.numel()
        block = _factory_block(source, self.tile_tails)
        shape = list(block.shape)
        # A join can keep ordinary tile axes compact even on a block
        # which has padding on another (folded) axis.
        for tail in self.tile_tails:
            for axis in tail.axes(source):
                if shape[axis] == tail.live:
                    shape[axis] = int(tail.block)
        physical = math.prod(shape)
        if count == physical:
            return count

        size = _FoldedSize(count)
        size.physical = physical
        for tail in self.tile_tails:
            axes, folds = tail.layout(source)
            for axis in axes:
                if source.size(axis) != shape[axis]:
                    # A tile surrounded by singletons still has its mask.
                    if size.physical == tail.block:
                        return tail.live
                    size.origins.append((tail.live, math.prod(shape[axis + 1 :])))
            for fold in folds:
                if source.size(fold.axis) != shape[fold.axis]:
                    inner = fold.inner * math.prod(shape[fold.axis + 1 :])
                    size.origins.append((tail.live, inner))
        return size

    def _tile_shape(self, source: torch.Tensor, shape: torch.Size) -> torch.Size:
        """Keep a tile's origin when a shape is reused in another factory."""
        dims = list(shape)
        for tail in self.tile_tails:
            axes, folds = tail.layout(source)
            for axis in axes:
                if dims[axis] == tail.live:
                    dims[axis] = tail.live
                elif dims[axis] == tail.block:
                    dims[axis] = tail.block
            for fold in folds:
                dim = dims[fold.axis]
                if not isinstance(dim, _FoldedSize):
                    dim = dims[fold.axis] = _FoldedSize(dim)
                    dim.physical = _factory_block(source, self.tile_tails).size(
                        fold.axis
                    )
                dim.origins.append((tail.live, fold.inner))
        return torch.Size(dims)

    def _factory_like(
        self,
        func: Callable[..., object],
        types: list[type[object]],
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> object:
        """Only the input's shape is read. Supply it without copying data."""
        source = (
            args[0]
            if args
            else next(v for k, v in kwargs.items() if k in ("input", "x", "a", "x1"))
        )
        if type(source) is not torch.Tensor:
            return self._dispatch(func, types, args, kwargs)
        layout = _ReductionLayout(source, set())
        template = source
        shape = list(source.shape)
        if layout.folds:
            block = _factory_block(source, self.tile_tails)
            for _, fold, _ in layout.folds:
                shape[fold.axis] = block.size(fold.axis)
        for tail, axis, _ in layout.axes:
            if shape[axis] == tail.live:
                shape[axis] = tail.block
        for axis, size in enumerate(shape):
            if size != source.size(axis):
                template = template.narrow(axis, 0, 1)
        if template is not source:
            template = template.expand(shape)
            if args:
                args = (template, *args[1:])
            else:
                kwargs = {k: template if v is source else v for k, v in kwargs.items()}
        result = cast("torch.Tensor", self._dispatch(func, types, args, kwargs))
        for tail, axis, kind in layout.axes:
            tail.record(result, axis, min(kind, _Axis.LOCAL))
        for tail, fold, kind in layout.folds:
            tail.record_fold(result, fold, min(kind, _Axis.LOCAL))
        return _factory_view(result, [source])

    def _dispatch_with_axes(
        self,
        func: Callable[..., object],
        types: list[type[object]],
        args: tuple[object, ...],
        kwargs: dict[str, object],
        name: str,
        operands: list[torch.Tensor],
        pointwise: bool,
        *,
        visible: list[torch.Tensor] | None = None,
    ) -> object:
        out = kwargs.get("out")
        if name == "flatten":
            start = args[1] if len(args) > 1 else kwargs.get("start_dim", 0)
            end = args[2] if len(args) > 2 else kwargs.get("end_dim", -1)
            flat = self._view_of_tile_axes(operands[0], [start, end], "flatten")
            if flat is not None:
                return flat
        replacements: dict[int, torch.Tensor] = {}
        divisor_pos = 0 if func in _REVERSE_DIVISION else 1
        divisor_key = "x2" if "x2" in kwargs else "other"
        if func in _COMPOUND_DIVISION:
            divisor_pos, divisor_key = 2, "tensor2"
        divisor = (
            args[divisor_pos] if len(args) > divisor_pos else kwargs.get(divisor_key)
        )
        divide = func in _DIVISION and type(divisor) is torch.Tensor
        inplace = (pointwise and name.startswith("__i")) or (
            name.endswith("_") and not name.endswith("__")
        )
        target = operands[0] if inplace else out
        if type(target) is torch.Tensor:
            self._materialize_broadcast(target)
        if divide or pointwise:
            replacements, marks = self._align_operands(
                operands,
                visible or operands,
                func,
                out,
                divisor if divide else None,
                inplace,
            )
        elif len(operands) == 1:
            source = operands[0]
            marks = [
                (tail, axis, kind)
                for tail in self.tile_tails
                for axis, kind in tail.axes(source).items()
            ]
        else:
            return self._dispatch(func, types, args, kwargs)

        # True division is floating point even with integer inputs.
        # Only integer arithmetic needs protection from a zero divisor.
        guard_divisor = (
            divide
            and func in _INTEGER_DIVISION
            and (
                func not in _DIV_WITH_ROUNDING_MODE
                or kwargs.get("rounding_mode") is not None
            )
            and all(is_integer_dtype(t.dtype) for t in operands)
        )
        folds = [
            (tail, operand, fold, kind)
            for operand in dict.fromkeys(operands)
            for tail in self.tile_tails
            for fold, kind in tail.folds(operand).items()
        ]
        if replacements:
            args = tuple(replacements.get(id(v), v) for v in args)
            kwargs = {
                k: replacements.get(id(v), v) if k != "out" or func in _DIVISION else v
                for k, v in kwargs.items()
            }

        if name == "squeeze" and (marks or folds):
            # A clipped axis may physically have just one element even
            # though it spans a full block in the compiled program. Only
            # squeeze genuine singleton dimensions. Preserve PyTorch's
            # validation of invalid or repeated dimensions.
            source = operands[0]
            protected = {
                axis
                for tail, axis, kind in marks
                if kind.may_be_short and tail.live == 1
            }
            if protected:
                dim = (
                    args[1] if len(args) > 1 else kwargs.get("dim", kwargs.get("axis"))
                )
                dims = (
                    tuple(range(source.ndim))
                    if dim is None
                    else dim
                    if isinstance(dim, (tuple, list))
                    else (dim,)
                )
                if all(
                    isinstance(d, int) and -source.ndim <= d < source.ndim for d in dims
                ):
                    normalized = tuple(cast("int", d) % source.ndim for d in dims)
                    if len(set(normalized)) == len(normalized):
                        args = (
                            source,
                            tuple(d for d in normalized if d not in protected),
                        )
                        kwargs = {}
        guarded_zeros = None
        if divide:
            safe = replacements.get(id(divisor), divisor)
            if guard_divisor:
                # The same storage can receive a masked load, then be
                # updated through a view. Preserve every valid divisor
                # and protect only inactive zeros, without touching aliases.
                masked = [(tail, f) for tail, t, f, _ in folds if t is divisor]
                masked.extend(
                    (tail, _Fold(axis, 1, False))
                    for tail in self.tile_tails
                    for axis, kind in tail.axes(divisor).items()
                    if kind.from_factory and safe.size(axis) == tail.block
                )
                if masked:
                    guarded = _mask_folded_axes(safe, masked, fill=1, only_zeros=True)
                    if folds:
                        guarded_zeros = guarded != safe
                    safe = guarded
            if len(args) > divisor_pos:
                args = (*args[:divisor_pos], safe, *args[divisor_pos + 1 :])
            else:
                kwargs = {**kwargs, divisor_key: safe}
        result = self._dispatch(func, types, args, kwargs)
        if guarded_zeros is not None and type(result) is torch.Tensor:
            from ..language.atomic_ops import _UNSIGNED_BITS

            # A merged axis exposes its padding. A protected zero divisor
            # contributes zero, while nonzero padding computes normally.
            bits = (
                result.view(_UNSIGNED_BITS[result.dtype])
                if result.dtype in _UNSIGNED_BITS
                else result
            )
            bits.masked_fill_(guarded_zeros, 0)
        if replacements:
            # A narrowed write updates the original buffer. Preserve
            # the identity and shape returned by out= and in-place ops.
            for original in (out, operands[0]):
                if type(original) is torch.Tensor and result is replacements.get(
                    id(original)
                ):
                    result = original
                    break
        if type(result) is torch.Tensor and (marks or folds):
            remap = None
            if len(operands) == 1 and not divide:
                source = operands[0]
                remap = self._axis_map(name, source, result, args, kwargs)
                marks = [
                    (tail, remap[axis], kind)
                    for tail, axis, kind in marks
                    if axis in remap
                    and not (
                        name in ("view", "reshape")
                        and kind.may_be_short
                        and (tail.axes(result) or tail.folds(result))
                    )
                ]
            for tail, axis, kind in marks:
                tail.record(result, axis, kind)
            if not inplace and name not in ("view", "reshape"):
                for tail, operand, fold, kind in folds:
                    dest = (
                        remap.get(fold.axis)
                        if remap is not None
                        else fold.axis + result.ndim - operand.ndim
                    )
                    if (
                        dest is not None
                        and dest >= 0
                        and result.size(dest)
                        == replacements.get(id(operand), operand).size(fold.axis)
                    ):
                        tail.record_fold(result, fold._replace(axis=dest), kind)
        if inplace or guarded_zeros is not None:
            self._update_packed(target)
        return result

    @staticmethod
    def _axis_map(
        name: str,
        source: torch.Tensor,
        result: torch.Tensor,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> dict[int, int]:
        """Map input axes by the operation, even on square blocks."""
        rank = source.ndim
        order = list(range(rank))

        def dims(arg: object) -> list[int]:
            values = arg if isinstance(arg, (tuple, list)) else (arg,)
            return [cast("int", d) % rank for d in values]

        if name in ("t", "T", "H"):
            order.reverse()
        elif name in ("mT", "mH", "adjoint"):
            order[-2:] = reversed(order[-2:])
        elif name in ("transpose", "swapaxes", "swapdims"):
            key = "axis" if name == "swapaxes" else "dim"
            a, b = dims(
                tuple(
                    args[i + 1] if len(args) > i + 1 else kwargs[f"{key}{i}"]
                    for i in range(2)
                )
            )
            order[a], order[b] = order[b], order[a]
        elif name in ("movedim", "moveaxis"):
            src = dims(args[1] if len(args) > 1 else kwargs["source"])
            dst = dims(args[2] if len(args) > 2 else kwargs["destination"])
            order = [d for d in order if d not in src]
            for dest, origin in sorted(zip(dst, src, strict=True)):
                order.insert(dest, origin)
        elif name == "permute":
            order = dims(kwargs.get("dims", args[1] if len(args) == 2 else args[1:]))
        elif name == "unsqueeze":
            dim = args[1] if len(args) > 1 else kwargs.get("dim", kwargs.get("axis"))
            order.insert(cast("int", dim) % result.ndim, -1)
        elif name == "select":
            order.pop(cast("int", args[1] if len(args) > 1 else kwargs["dim"]))
        elif name == "narrow":
            return {d: d for d in order if source.size(d) == result.size(d)}
        elif name == "squeeze":
            dim = args[1] if len(args) > 1 else kwargs.get("dim", kwargs.get("axis"))
            removed = order if dim is None else dims(dim)
            order = [d for d in order if source.size(d) != 1 or d not in removed]
        elif name == "expand":
            return {d: d + result.ndim - rank for d in order}
        elif result.shape != source.shape:
            if name not in ("view", "reshape", "flatten"):
                return {}
            before = [i for i, d in enumerate(source.shape) if d != 1]
            after = [i for i, d in enumerate(result.shape) if d != 1]
            if [source.size(i) for i in before] != [result.size(i) for i in after]:
                return {}
            return dict(zip(before, after, strict=True))
        return {origin: dest for dest, origin in enumerate(order)}

    def _join_tail(
        self,
        func: Callable[..., object],
        types: list[type[object]],
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> object:
        """Align the axes that must agree across stack/cat inputs."""
        tensors = cast("list[torch.Tensor]", args[0] if args else kwargs["tensors"])
        stack = func is torch.stack
        # PyTorch ignores (0,) inputs for cat's shape, but they still
        # participate in dtype promotion. Keep them in the native call.
        original = tensors
        if not stack:
            tensors = [t for t in tensors if t.shape != (0,)]
        if not tensors:
            return self._dispatch(func, types, args, kwargs)
        rank = tensors[0].ndim + stack
        dim = cast(
            "int",
            args[1] if len(args) > 1 else kwargs.get("dim", kwargs.get("axis", 0)),
        )
        if dim < 0:
            dim += rank
        marks: list[tuple[_TileTail, int, _Axis]] = []
        cuts: dict[int, int] = {}
        folds: dict[tuple[_TileTail, _Fold], _Axis] = {}
        hidden: set[int] = set()
        out = kwargs.get("out")

        def dest(axis: int) -> int:
            return axis + (stack and axis >= dim)

        for tail in self.tile_tails:
            for tensor in tensors:
                axes, merged = tail.layout(tensor)
                for axis, kind in axes.items():
                    if not stack and axis == dim:
                        continue
                    if tensor.size(axis) == tail.live and all(
                        axis < t.ndim and t.size(axis) in (tail.live, tail.block)
                        for t in tensors
                    ):
                        cuts[axis] = tail.live
                    marks.append((tail, dest(axis), kind))
                for fold, kind in merged.items():
                    key = (tail, fold)
                    folds[key] = max(folds.get(key, kind), kind)
        # Cat may lose the common fold pattern, but still has to read
        # all the physical lanes of each input on the concatenated axis.
        merged_axes = {f.axis for _, f in folds}
        compact_output = False
        if merged_axes:
            blocks = {
                id(t): b
                for t in (*tensors, out)
                if type(t) is torch.Tensor
                and (b := _factory_block(t, self.tile_tails)) is not t
            }
            self._align_folded(
                tensors,
                blocks,
                out,
                stack_dim=dim if stack else None,
                cat_dim=None if stack else dim,
            )
            for tail, fold in list(folds):
                axis = fold.axis
                # Only a pattern repeated across the whole cat axis
                # can be split back into its component tile axes.
                if (
                    not stack
                    and axis == dim
                    and not all(
                        fold in tail.folds(blocks.get(id(t), t)) for t in tensors
                    )
                ):
                    if (
                        type(out) is torch.Tensor
                        and out.ndim == rank
                        and out.size(dim) == sum(t.size(dim) for t in tensors)
                    ):
                        # This destination holds the live values. The
                        # concatenated axis has no common physical layout.
                        compact_output = True
                        merged_axes.discard(dim)
                    del folds[tail, fold]
                    continue
                if all(
                    axis < t.ndim and t.size(axis) != blocks.get(id(t), t).size(axis)
                    for t in tensors
                ):
                    hidden.add(dest(axis))

            def merged_block(t: torch.Tensor, axes: set[int]) -> torch.Tensor:
                # Ordinary tile axes still join at their live lengths.
                # Only merged dimensions supply padding as data.
                block = blocks.get(id(t), t)
                if not stack and dim not in axes and block.size(dim) != t.size(dim):
                    # Flattening across gaps can copy. The destination
                    # must keep its writable live view.
                    cat_folds = [
                        (tail, f)
                        for tail in self.tile_tails
                        for f in tail.folds(block)
                        if f.axis == dim
                    ]
                    if t is out and cat_folds:
                        return t
                    block = _resize_folded_axes(block, cat_folds)
                for i, n in enumerate(t.shape):
                    if i not in axes and block.size(i) != n:
                        block = block.narrow(i, 0, n)
                return block

            if type(out) is torch.Tensor and out.ndim == rank:
                target = (
                    out
                    if compact_output
                    else merged_block(out, {dest(i) for i in merged_axes})
                )
                storage = out.untyped_storage()
                pair = self._storage_views.get(storage)
                # The physical side of a packed pair keeps its tile marks.
                packed = pair is not None and storage is pair.live.untyped_storage()
                compact_output = target is out and (
                    compact_output or id(out) in blocks or packed
                )
                if (
                    compact_output
                    and not stack
                    and out.size(dim) == sum(t.size(dim) for t in tensors)
                ):
                    merged_axes.discard(dim)
                kwargs = {**kwargs, "out": target}

            sources = tensors
            tensors = [merged_block(t, merged_axes) for t in sources]
            if compact_output:
                assert isinstance(out, torch.Tensor)
                # A compact destination can be reused after its contents
                # lost their fold pattern. Match the other axes to its
                # visible shape on every write, without touching padding
                # that could belong to another alias.
                for i, source in enumerate(sources):
                    if (stack or dim not in merged_axes) and all(
                        source.size(d) == out.size(dest(d)) for d in merged_axes
                    ):
                        tensors[i] = source
                        continue
                    short = []
                    for axis in merged_axes:
                        if not stack and axis == dim:
                            continue
                        width = out.size(dest(axis))
                        if tensors[i].size(axis) == width:
                            continue
                        # A full-width operand can borrow the layout
                        # from a compact sibling.
                        for operand in (source, *sources):
                            # The input can show its physical rows and
                            # still know the layout of its own live rows.
                            if operand is not source and operand.size(axis) != width:
                                continue
                            layout = blocks.get(id(operand), operand)
                            parts = [
                                (tail, f)
                                for tail in self.tile_tails
                                for f in tail.folds(layout)
                                if f.axis == axis
                            ]
                            if parts:
                                short.extend(parts)
                                break
                    tensors[i] = _resize_folded_axes(tensors[i], short)
        if cuts:
            tensors = [
                t[tuple(slice(cuts.get(i)) for i in range(t.ndim))] for t in tensors
            ]
        if cuts or merged_axes:
            if len(original) != len(tensors):
                aligned = iter(tensors)
                tensors = [t if t.shape == (0,) else next(aligned) for t in original]
            if args:
                args = (tensors, *args[1:])
            else:
                kwargs = {**kwargs, "tensors": tensors}
        result = cast("torch.Tensor", self._dispatch(func, types, args, kwargs))
        if compact_output:
            # Native out= mirrored the live writes. Never reattach
            # stale padding or clip the visible values a second time.
            return result
        for tail, axis, kind in marks:
            tail.record(result, axis, kind)
        for (tail, fold), kind in folds.items():
            tail.record_fold(result, fold._replace(axis=dest(fold.axis)), kind)
        if out is not None:
            return out
        return _factory_view(result, [], hidden=hidden) if hidden else result

    def _reduce_tail(
        self,
        func: Callable[..., object],
        types: list[type[object]],
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> object:
        """Reduce live lanes and carry the other axes to the result."""
        name = next((k for k in ("input", "x", "a", "x1") if k in kwargs), "input")
        value = args[0] if args else kwargs.get(name)
        if type(value) is not torch.Tensor:
            return self._dispatch(func, types, args, kwargs)
        op = func.__name__
        # Norms take p before dim, order statistics take k or q.
        quantile = op in ("quantile", "nanquantile")
        pos = (
            2
            if quantile
            or op in ("norm", "linalg_norm", "linalg_vector_norm", "kthvalue", "topk")
            else 1
        )
        default = -1 if op in ("mode", "kthvalue", "topk", "sort", "argsort") else None
        dims = (
            args[pos]
            if len(args) > pos
            else kwargs.get("dim", kwargs.get("axis", default))
        )
        # var(False) and std(False) pass unbiased, with no dim.
        if isinstance(dims, int) and not isinstance(dims, bool):
            dims = (dims,)
        if (
            isinstance(dims, (tuple, list))
            and dims
            and value.ndim
            and all(isinstance(d, int) for d in dims)
        ):
            reduced = {d % value.ndim for d in dims}
        else:
            reduced = set(range(value.ndim))
        layout = _ReductionLayout(value, reduced, op=op)
        q = args[1] if len(args) > 1 else kwargs.get("q")
        leading = int(quantile and isinstance(q, torch.Tensor) and q.ndim == 1)
        block = _factory_block(value, self.tile_tails)
        clipped = {
            axis
            for _, axis, _ in layout.axes
            if block is not value
            and axis not in reduced
            and value.size(axis) != block.size(axis)
        }
        clipped.update(
            f.axis
            for _, f, _ in layout.folds
            if f.axis not in reduced and value.size(f.axis) != block.size(f.axis)
        )
        if not clipped and not any(
            value.size(f.axis) != block.size(f.axis) for _, f, _ in layout.folds
        ):
            block = value
        out = kwargs.get("out")
        targets: dict[int, torch.Tensor] = {}
        if block is not value and out is not None:
            # Keep native live-size writes unless every destination has
            # room for the surviving physical axes. Never resize a short
            # output just because the input has a backing block.
            for target in tree_leaves(out):
                if type(target) is not torch.Tensor:
                    continue
                dest = _factory_block(target, self.tile_tails)
                kept = layout.kept_axes(dest, leading)
                if len(kept) != dest.ndim or any(
                    dest.size(kept.index(axis)) != block.size(axis) for axis in clipped
                ):
                    block = value
                    break
                targets[id(dest)] = target
            if block is not value:
                kwargs = {
                    **kwargs,
                    "out": tree_map_only(
                        torch.Tensor, lambda t: _factory_block(t, self.tile_tails), out
                    ),
                }
        padding = layout.surviving_padding(block)
        # A merged dimension is an independent physical extent in generated
        # reductions. Keep eager statistics on the live elements, and keep
        # the eager interpretation of implicit multi-axis reductions, which
        # have no compiled counterpart.
        clip_folds = (dims is None and value.ndim > 1) or op in (
            "mean",
            "nanmean",
            "std",
            "std_mean",
            "var",
            "var_mean",
        )
        masked = layout.live_input(block, clip_folds=clip_folds)
        if masked is not value:
            if args:
                args = (masked, *args[1:])
            else:
                kwargs = {**kwargs, name: masked}
        result = self._dispatch(func, types, args, kwargs)
        if block is value and not padding:
            for output in tree_leaves(result):
                if type(output) is torch.Tensor:
                    layout.record(output, leading)
            return result

        first = result[0] if isinstance(result, tuple) else result

        def live_result(output: torch.Tensor) -> torch.Tensor:
            kept = layout.kept_axes(output, leading)
            if padding:
                # The compiler masks the entire input with the identity,
                # including rows a later independent store can observe.
                # Fill the smaller result to avoid copying an expanded input.
                filled = _mask_folded_axes(
                    output,
                    [(t, f._replace(axis=kept.index(f.axis))) for t, f in padding],
                    fill=_reduction_padding(op, output.dtype, output is first),
                )
                if out is None:
                    output = filled
                else:
                    output.copy_(filled)
                    self._update_packed(output)
            layout.record(output, leading)
            if out is not None:
                return targets.get(id(output), output)
            hidden = {dest for dest, axis in enumerate(kept) if axis in clipped}
            return _factory_view(output, [], hidden=hidden)

        return tree_map_only(torch.Tensor, live_result, result)

    def _materialize_broadcast(self, target: torch.Tensor) -> None:
        """An in-place update consumes a product's masked zeros once.

        Write them into the original storage, then retire the deferred
        mask on every view. Otherwise a later read through a different
        alias masks the values just computed by the update.
        """
        for tail in self.tile_tails:
            if tail.live != 1:
                continue
            for value, (_, axes, folds) in tail.values.items():
                if (
                    _Axis.BROADCAST not in axes.values()
                    and _Axis.BROADCAST not in folds.values()
                ) or value.untyped_storage() is not target.untyped_storage():
                    continue
                # A narrow view can cover only part of the product.
                padding = _broadcast_padding(value, value, self.tile_tails)
                _mask_folded_axes(value, padding, fill=0, inplace=True)
                for axis, kind in axes.items():
                    if kind is _Axis.BROADCAST:
                        axes[axis] = _Axis.LOAD
                for fold, kind in folds.items():
                    if kind is _Axis.BROADCAST:
                        folds[fold] = _Axis.LOAD

    def _align_operands(
        self,
        operands: list[torch.Tensor],
        visible: list[torch.Tensor],
        func: Callable[..., object],
        out: object,
        divisor: object,
        inplace: bool,
    ) -> tuple[dict[int, torch.Tensor], list[tuple[_TileTail, int, _Axis]]]:
        """Match live axes from the right without treating a clipped last
        lane as a broadcast. A separate block-wide operand needs all its
        lanes, including earlier iterations of a loop-carried accumulator.
        A clipped load supplies zero for missing lanes. A factory keeps
        its actual values across the block, even after a copy or mutation.
        A range from this tile shares the mask at a subsequent reduction.
        """
        rank = max(t.ndim for t in operands)
        changes: dict[int, torch.Tensor] = {}
        marks = []
        target = operands[0] if inplace else out
        for tail in self.tile_tails:
            axes = [
                {rank - t.ndim + i: kind for i, kind in tail.axes(t).items()}
                for t in operands
            ]
            for axis in set().union(*axes):
                dim = axis - rank
                full = [
                    i
                    for i, t in enumerate(operands)
                    if -dim <= t.ndim and t.size(dim) == tail.block
                ]
                # Multiplication by a masked load keeps the mask even
                # with an independent range. Addition must include the
                # other operand's lanes unless it shares the tile. Two
                # coincident live views do not expose each other's padding.
                independent = func not in _PRODUCTS and any(
                    axis not in axes[i] and visible[i].size(dim) != tail.live
                    for i in full
                )
                kind = max(origins[axis] for origins in axes if axis in origins)
                factory_output = (
                    type(out) is torch.Tensor
                    and -dim <= out.ndim
                    and out.size(dim) == tail.block
                    and tail.axes(out).get(dim + out.ndim, _Axis.BLOCK).from_factory
                )
                if kind in (_Axis.LOAD, _Axis.BROADCAST) and (
                    factory_output
                    or any(
                        axes[i].get(axis) in (_Axis.FACTORY, _Axis.LOCAL) for i in full
                    )
                ):
                    kind = _Axis.MIXED
                live = [
                    t
                    for t, origins in zip(operands, axes, strict=True)
                    if origins.get(axis, _Axis.BLOCK).may_be_short
                ]
                # Keep the physical width for block-wide consumers, e.g.
                # a store through an independent range. Only divide over
                # the overlap (padding can be a zero divisor), and never
                # resize a short output to hold the padded lanes.
                short_output = (
                    tail.axes(target).get(dim + target.ndim)
                    if type(target) is torch.Tensor
                    and -dim <= target.ndim
                    and target.size(dim) == tail.live
                    else None
                )
                masked_divisor = func in _DIVISION and any(
                    t is divisor
                    and axis in origins
                    and (
                        t.size(dim) == tail.live
                        or origins[axis] in (_Axis.LOAD, _Axis.BROADCAST)
                    )
                    for t, origins in zip(operands, axes, strict=True)
                )
                # A plain slice can already have the live shape. It has
                # no block representation or implied padding, so preserve
                # that match. Genuine singletons can still broadcast.
                live_shape = (
                    kind.from_factory
                    and tail.live > 1
                    and any(
                        axis not in origins
                        and -dim <= t.ndim
                        and t.size(dim) == tail.live
                        for t, origins in zip(operands, axes, strict=True)
                    )
                )
                if short_output is not None or (
                    live and (masked_divisor or live_shape)
                ):
                    marks.append((tail, axis, kind))
                    for t in (*operands, out):
                        if (
                            type(t) is torch.Tensor
                            and -dim <= t.ndim
                            and t.size(dim) == tail.block
                        ):
                            changes[id(t)] = changes.get(id(t), t).narrow(
                                dim, 0, tail.live
                            )
                    continue
                if (
                    kind is _Axis.LOAD
                    and tail.live == 1
                    and func in _PRODUCTS
                    and full
                    and any(t.size(dim) == 1 for t in live)
                ):
                    kind = _Axis.BROADCAST
                elif kind is _Axis.BROADCAST and func not in _PRODUCTS and full:
                    kind = _Axis.LOAD
                if not independent:
                    marks.append((tail, axis, kind))
                if not (full or factory_output) or not live:
                    continue
                for t in live:
                    # The original load was padded once. A later operation
                    # must retain the values computed in the padded lanes.
                    if (
                        t.size(dim) == tail.block
                        and tail.axes(t)[dim + t.ndim] is not _Axis.BROADCAST
                    ):
                        continue
                    # Keep the native broadcast's full storage for a
                    # product that can also be used outside the iteration.
                    if tail.live == 1 and func in _PRODUCTS and kind is not _Axis.MIXED:
                        continue
                    value = changes.get(id(t), t)
                    shape = list(value.shape)
                    shape[dim] = tail.block - tail.live
                    padding = value.new_zeros(shape)
                    changes[id(t)] = torch.cat(
                        (value.narrow(dim, 0, tail.live), padding),
                        dim=dim,
                    )
        return changes, marks

    def _dispatch(
        self,
        func: Callable[..., object],
        types: list[type[object]],
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> object:
        # Unlike an in-place update, out= can replace a previous result
        # with an unrelated one of the same shape. The caller has captured
        # the input axes, even if an input is also the output buffer.
        out = kwargs.get("out")
        if not self.tile_tails or out is None:
            return self._call(func, types, args, kwargs)
        targets = tree_leaves(out)
        for target in targets:
            if type(target) is torch.Tensor:
                for tail in self.tile_tails:
                    tail.values.pop(target, None)
                    tail.blocks.pop(target, None)

        # Mirror every successful out= write, including factories and
        # joins, before the caller substitutes visible aliases for blocks.
        result = self._call(func, types, args, kwargs)
        for target in targets:
            self._update_packed(target)
        return result

    def _call(
        self,
        func: Callable[..., object],
        types: list[type[object]],
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> object:
        if func in self._func_handlers:
            dtype = kwargs.get("dtype")
            if isinstance(dtype, type) and dtype in _PYTHON_SCALAR_DTYPES:
                kwargs = {**kwargs, "dtype": _PYTHON_SCALAR_DTYPES[dtype]}
            # PyTorch passes through the caller's spelling, including
            # NumPy aliases of input. Bind it once for these handlers.
            if not args and func in (
                torch.reshape,
                torch.addmm,
                torch.baddbmm,
                torch.rand_like,
                torch.randn_like,
            ):
                for name in ("input", "x", "a", "x1"):
                    if name in kwargs:
                        kwargs = dict(kwargs)
                        args = (kwargs.pop(name),)
                        break
            return self._func_handlers[func](args, kwargs)

        if (
            func in _UNSIGNED_ARITHMETIC
            and RefModeContext.has_current()
            and RefModeContext.current().in_device_code
        ):
            if (result := self._unsigned_arithmetic(func, args, kwargs)) is not None:
                return result
        func_name = getattr(func, "__name__", None)
        if func_name:
            if func_name in self._method_handlers:
                return self._method_handlers[func_name](args, kwargs)
            if func_name in self._binary_op_names:
                return self._handle_binary_op(func, args, kwargs)
            if func_name == "__getitem__":
                return self._handle_getitem(args, kwargs)
            if func_name == "__setitem__":
                return self._handle_setitem(args, kwargs)

        if func in self._binary_ops:
            return self._handle_binary_op(func, args, kwargs)

        return super().__torch_function__(func, types, args, kwargs)

    def _handle_mm_with_bias(
        self,
        args: tuple[object, ...],
        kwargs: dict[str, object],
        mm_func: object,
        op_name: str,
    ) -> torch.Tensor:
        """Handle torch.addmm/baddbmm with mixed precision support."""
        # PyTorch owns explicit output dtype, alias and autograd checks.
        # The fourth argument is a dtype in the modern positional overload
        # and a tensor in the deprecated scalar-first overloads.
        op = getattr(torch, op_name)
        if (
            (len(args) == 4 and not isinstance(args[3], torch.Tensor))
            or kwargs.get("out") is not None
            or kwargs.get("out_dtype") is not None
        ):
            return op(*args, **kwargs)

        names = ("mat1", "mat2") if op_name == "addmm" else ("batch1", "batch2")
        operands = list(args)
        operands.extend(
            kwargs[name] for name in ("input", "x", "a", "x1", *names) if name in kwargs
        )
        # __torch_function__ receives the original arguments, including
        # addmm(beta, input, [alpha,] mat1, mat2) and its batched form.
        beta = cast(
            "float", operands.pop(0) if len(operands) > 3 else kwargs.get("beta", 1)
        )
        alpha = cast(
            "float", operands.pop(1) if len(operands) == 4 else kwargs.get("alpha", 1)
        )
        bias, mat1, mat2 = cast("list[torch.Tensor]", operands)
        if (
            mat1.is_cuda
            and mat1.dtype == mat2.dtype == torch.float16
            and bias.dtype in (torch.float16, torch.float32)
        ):
            # Preserve PyTorch's default FP32 accumulation even under
            # autocast or allow_fp16_accumulation. Half accumulation can
            # overflow before adding the bias, and cuBLAS can reject an
            # FP32 output with half inputs under that setting.
            with torch.autocast("cuda", enabled=False):
                return op(
                    bias.float(), mat1.float(), mat2.float(), beta=beta, alpha=alpha
                ).to(bias.dtype)
        if mat1.dtype == bias.dtype:
            return op(*args, **kwargs)

        assert mat1.dtype == mat2.dtype, (
            f"Matrix dtypes must match for torch.{op_name}: "
            f"mat1.dtype={mat1.dtype}, mat2.dtype={mat2.dtype}"
        )

        result = cast("Callable[..., torch.Tensor]", mm_func)(
            mat1, mat2, out_dtype=bias.dtype
        )
        if alpha != 1:
            result = result * alpha
        if result.dtype != bias.dtype:
            result = result.to(bias.dtype)
        return result if beta == 0 else result + (beta * bias)

    def _view_of_tile_axes(
        self,
        tensor: torch.Tensor,
        dims: list[Any],
        method_name: str,
        *,
        visible: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Infer view dimensions in block units, then use the actual lengths.

        In the block shape a clipped singleton is still distinct from a
        size-one dimension inserted by view(1, -1). Each tile axis spans
        block * inner elements, where inner is the product of the dimensions
        to its right. This also identifies it inside a merged dimension
        such as tile.block_size * 2, even after arithmetic produced an int.
        """
        from ..language.ref_tile import RefTile

        if not tensor.numel() or not all(isinstance(d, (int, RefTile)) for d in dims):
            return None
        shape = list(tensor.shape)
        origins: dict[_Fold, list[tuple[_TileTail, _Axis]]] = {}
        for tail in self.tile_tails:
            axes, folds = tail.layout(tensor)
            for axis, kind in axes.items():
                if kind.may_be_short:
                    fold = _Fold(axis, 1, tensor.size(axis) == tail.live)
                    origins.setdefault(fold, []).append((tail, kind))
            for fold, kind in folds.items():
                origins.setdefault(fold, []).append((tail, kind))
        if not origins:
            return None
        # Coincident tile axes share one size, but retain both origins.
        for fold, tails in origins.items():
            if fold.short:
                tail, _ = tails[0]
                shape[fold.axis] = shape[fold.axis] // tail.live * tail.block
        flat = tensor.flatten(*dims) if method_name == "flatten" else None
        if flat is not None:
            start, end = (d % tensor.ndim for d in dims)
            dims = [*shape[:start], -1, *shape[end + 1 :]]
        target = [d._block_size if isinstance(d, RefTile) else d for d in dims]
        count = math.prod(shape)
        # Restore saved folded widths before inferring -1, even for a
        # compact copy backed by a block. An explicit live shape on that
        # copy still goes through the native view check in _live_reshape.
        restore = (
            visible is not None
            and (visible is tensor or -1 in target)
            and any(isinstance(d, _FoldedSize) and d.physical != d for d in dims)
        )
        if restore:
            target = [
                cast("int", _factory_size(d)) if isinstance(d, _FoldedSize) else d
                for d in target
            ]
        fixed = math.prod(d for d in target if d != -1)
        inferred = None
        if target.count(-1) == 1 and fixed > 0 and count % fixed == 0:
            inferred = target.index(-1)
            target[inferred] = count // fixed
        if any(d <= 0 for d in target) or math.prod(target) != count:
            if visible is not None and visible is not tensor:
                # Arithmetic on size() and numel() can produce an ordinary
                # integer. A shape that fits only the live load must use
                # that load, including its native view/copy semantics.
                sizes = cast("list[int]", convert_size_arg(dims))
                if all(d > 0 for d in sizes) and math.prod(sizes) == visible.numel():
                    return self._live_reshape(
                        visible, tensor, sizes, method_name, origins
                    )
            return None

        sizes = target.copy()
        mapped = []
        literals = set()
        clip = set()
        for fold, tails in origins.items():
            tail, _ = tails[0]
            stride = fold.inner * math.prod(shape[fold.axis + 1 :])
            for dest, width in enumerate(target):
                step = math.prod(target[dest + 1 :])
                if stride % step == 0 and (width * step) % (stride * tail.block) == 0:
                    literal = (
                        flat is None
                        and inferred is not None
                        and dest != inferred
                        and type(dims[dest]) is int
                    )
                    if (
                        literal
                        and not fold.short
                        and width == tail.block
                        and any(
                            kind is _Axis.LOCAL or fold in t.folds(tensor)
                            for t, kind in tails
                        )
                    ):
                        # Infer a literal view of hl.full from the live
                        # shape, and adjust merged dimensions before
                        # splitting them. A simple torch factory can
                        # keep its backing through the reshape.
                        clip.add(fold)
                    if fold.short or fold in clip:
                        # int(t.block_size) and an equal literal look alike.
                        # A load already had live rows, so x[t, :].view(4, -1)
                        # can request four rows. A torch factory had block
                        # rows, so infer its row length before clipping.
                        if literal and any(
                            kind is not _Axis.FACTORY for _, kind in tails
                        ):
                            literals.add(dest)
                        sizes[dest] = sizes[dest] // tail.block * tail.live
                    mapped.extend(
                        (
                            t,
                            _Fold(dest, stride // step, fold.short or fold in clip),
                            kind,
                        )
                        for t, kind in tails
                    )
                    break
            else:
                # A split through the tile axis can require a ragged
                # result. Let native view/reshape check the live shape.
                return None
        if clip:
            # Infer the literal regrouping from the actual live view. A
            # slice of the backing block can have artificial row gaps.
            if visible is not None and visible.numel() == math.prod(sizes):
                tensor = visible
            elif not any(f.short for f in origins):
                tensor = self._clip_folds(tensor, {f: origins[f][0][0] for f in clip})
            else:
                tensor = _resize_folded_axes(
                    tensor,
                    [
                        (tails[0][0], fold)
                        for fold, tails in origins.items()
                        if fold.short or fold in clip
                    ],
                )
        if literals and inferred is not None:
            # Test the literal widths after clipping the other axes. Only
            # the literal and inferred dimensions lose their tile layout.
            candidate = sizes.copy()
            for dest in literals:
                candidate[dest] = target[dest]
            candidate[inferred] = 1
            length, remainder = divmod(tensor.numel(), math.prod(candidate))
            if not remainder:
                candidate[inferred] = length
                sizes = candidate
                mapped = [
                    (t, f, kind)
                    for t, f, kind in mapped
                    if f.axis not in literals and f.axis != inferred
                ]
        result = flat if flat is not None else getattr(tensor, method_name)(sizes)
        for dest, d in enumerate(dims):
            if (
                isinstance(d, RefTile)
                and sizes[dest] == d._block_size
                and not any(
                    t.tile is d and f.axis == dest and kind.from_factory
                    for t, f, kind in mapped
                )
            ):
                result = result.narrow(dest, 0, d._live_size)
        # A merged dimension no longer carries the tile's reduction mask.
        # Materialize its missing lanes once, before any scalar arithmetic,
        # shape queries or aliases. Keep the component axes for a subsequent
        # split, live statistics and guarded integer division.
        expand = [
            (tail, f)
            for tail, f, _ in mapped
            if f.short and target[f.axis] != tail.block
        ]
        if expand:
            result = _resize_folded_axes(result, expand, short=set())
        broadcast = False
        for tail, fold, kind in mapped:
            # An explicit literal split, e.g. flat.reshape(2, 4),
            # has no tile mask. Keep its fold for a later reshape that
            # does name the tile and for guarded integer division.
            if target[fold.axis] == tail.block and not (
                flat is None
                and inferred is None
                and type(dims[fold.axis]) is int
                and tail.folds(tensor)
            ):
                tail.record(result, fold.axis, kind)
            else:
                # A split back into a tile can hide these physical lanes
                # just like a factory, while still sharing their storage.
                if kind is _Axis.LOAD:
                    kind = _Axis.MIXED
                tail.record_fold(result, fold._replace(short=False), kind)
                broadcast |= kind is _Axis.BROADCAST
        if broadcast:
            self._materialize_broadcast(result)
        result = record_tile_shape(result, dims, _Axis.FACTORY)
        if restore:
            return _factory_view(result, [], requested=dims)
        return result

    def _live_reshape(
        self,
        value: torch.Tensor,
        block: torch.Tensor,
        sizes: list[int],
        method_name: str,
        origins: dict[_Fold, list[tuple[_TileTail, _Axis]]],
    ) -> torch.Tensor:
        """Reshape the live elements and recover the backing shape, if any.

        Work from the inside out so both shapes have the same stride at
        each step. For example, (t, 6) -> (3 * t, 2) keeps the tile at a
        stride of six, three positions apart in the first output axis.
        A literal that cuts across a tile has only a live interpretation.
        """
        result = getattr(value, method_name)(sizes)
        target = sizes.copy()
        for fold in sorted(origins, key=lambda f: (-f.axis, f.inner)):
            if value.size(fold.axis) == block.size(fold.axis):
                continue
            tail, _ = origins[fold][0]
            stride = fold.inner * math.prod(block.shape[fold.axis + 1 :])
            step = 1
            for dest in reversed(range(len(target))):
                if (
                    stride % step == 0
                    and target[dest] * step % (stride * tail.live) == 0
                ):
                    # An earlier expansion can make this a _BlockSize.
                    # Divide by the next live length, not its block width.
                    target[dest] = target[dest] // int(tail.live) * tail.block
                    break
                step *= target[dest]
            else:
                return result
        if math.prod(target) != block.numel():
            return result
        # The native operation above already checked view compatibility.
        # A singleton can be contiguous only at live width. Never attach
        # an independent physical copy to a real live alias in that case.
        physical = self._view_of_tile_axes(block, target, "reshape")
        if physical is not None:
            if (
                result.untyped_storage() is value.untyped_storage()
                and physical.untyped_storage() is not block.untyped_storage()
            ):
                return result
            if result.untyped_storage() is not value.untyped_storage():
                # reshape copied a non-contiguous input. Its two layouts
                # must now alias each other independently of the source.
                region = physical.view(block.shape)[
                    tuple(slice(n) for n in value.shape)
                ]
                result = self._pack_live(region, result.view(value.shape), sizes)
            _record_block(result, physical, self.tile_tails)
        return result

    def _handle_size_arg_method(
        self, args: tuple[object, ...], kwargs: dict[str, object], method_name: str
    ) -> torch.Tensor:
        """Handle tensor methods that take size arguments (expand, view, reshape)."""
        tensor = cast("torch.Tensor", args[0])

        shape = kwargs.get(
            "shape", kwargs.get("size", args[1] if len(args) == 2 else args[1:])
        )
        device = bool(self.tile_tails) and RefModeContext.current().in_device_code
        dims = list(shape) if isinstance(shape, (tuple, list)) else [shape]
        if self.tile_tails:
            dims = [_tile_dim(d) for d in dims]
        if device and method_name == "expand":
            # An unchanged live extent (including expand_as on a plain
            # tensor) also leaves the corresponding backing axis intact.
            block = _factory_block(tensor, self.tile_tails)
            if block is not tensor:
                saved = self._tile_shape(tensor, tensor.shape)
                for axis, dim in enumerate(dims):
                    src = axis + tensor.ndim - len(dims)
                    if src >= 0 and type(dim) is int and dim in (-1, tensor.size(src)):
                        if isinstance(saved[src], _FoldedSize):
                            dims[axis] = saved[src]
                        elif dim != -1:
                            dims[axis] = block.size(src)
                tensor = block
        if self.tile_tails and method_name != "expand":
            block = _factory_block(tensor, self.tile_tails)
            result = self._view_of_tile_axes(block, dims, method_name, visible=tensor)
            if result is not None:
                return result
            if (
                block is not tensor
                and all(isinstance(d, int) and d > 0 for d in dims)
                and math.prod(cast("list[int]", dims)) == block.numel()
            ):
                tensor = block
        # For a physically short input infer -1 from the live extent,
        # including when a previous tile-sized factory is viewed with
        # tile.block_size. A full-width input such as arange(t.block_size
        # * 2) needs the opposite order: reshape at block width and only
        # then cut the rows. Expand cannot shrink an existing non-unit axis.
        cuts: dict[int, int] = {}
        reshaped = False
        for tail in self.tile_tails:
            short = any(tensor.size(i) == tail.live for i in tail.axes(tensor))
            for axis, dim in enumerate(dims):
                if dim is tail.block and short and method_name != "expand":
                    dims[axis] = tail.tile
                    reshaped = True
                if dim is not tail.tile:
                    continue
                if method_name == "expand":
                    source_axis = axis + tensor.ndim - len(dims)
                    # A leading axis or a true singleton broadcasts through
                    # the entire block. A load clipped to one live lane is
                    # still a tile, so it cannot supply those extra lanes.
                    if (
                        source_axis < 0
                        or tensor.size(source_axis) == tail.block
                        or tensor.size(source_axis) == 1
                        and not any(
                            source_axis in t.axes(tensor) for t in self.tile_tails
                        )
                    ):
                        dims[axis] = tail.block
                elif not short and not (
                    not tail.axes(tensor)
                    and tensor.ndim == len(dims)
                    and tensor.size(axis) == tail.live
                ):
                    cuts[axis] = tail.live
        method = getattr(tensor, method_name)
        if method_name == "expand" and self.tile_tails:
            # A folded size can have gaps. Expand the block to the
            # physical length and the visible alias to the live length,
            # so an unchanged view still writes through to its source.
            if any(isinstance(d, _FoldedSize) and d != d.physical for d in dims):
                physical = [
                    _factory_size(d) if isinstance(d, _FoldedSize) else d for d in dims
                ]
                requested = list(shape) if isinstance(shape, (tuple, list)) else [shape]
                for axis, dim in enumerate(dims):
                    if isinstance(dim, _FoldedSize):
                        requested[axis] = dim
                block = record_tile_shape(
                    method(convert_size_arg(physical)), requested, _Axis.FACTORY
                )
                live = cast("torch.Tensor", args[0]).expand(
                    cast("list[int]", convert_size_arg(requested))
                )
                _record_block(live, block, self.tile_tails)
                return live
            return record_tile_shape(
                method(convert_size_arg(dims)), shape, _Axis.FACTORY
            )
        if cuts or reshaped:
            sizes = cast("list[int]", convert_size_arg(dims))
            for axis in cuts:
                sizes[axis] = cast("RefTile", dims[axis])._block_size
            fixed = math.prod(d for d in sizes if d != -1)
            if tensor.numel() == fixed or (
                -1 in sizes and fixed and tensor.numel() % fixed == 0
            ):
                result = method(sizes)
                if cuts:
                    result = result[
                        tuple(slice(cuts.get(i)) for i in range(result.ndim))
                    ]
                return record_tile_shape(result, dims, _Axis.FACTORY)
        sizes = [convert_size_arg(size) for size in args[1:]]
        kwargs = {
            key: convert_size_arg(value) if key in ("size", "shape") else value
            for key, value in kwargs.items()
        }
        result = method(*sizes, **kwargs)
        if (
            self.tile_tails
            and method_name != "expand"
            and result.shape == tensor.shape
            and not any(dim is tail.tile for dim in dims for tail in self.tile_tails)
        ):
            # A no-op reshape keeps the input axis, even if the spelling
            # of its size changed from a literal to tile.block_size.
            return result
        return record_tile_shape(result, shape, _Axis.FACTORY)

    def _handle_factory_func(
        self,
        args: tuple[object, ...],
        kwargs: dict[str, object],
        func: object,
    ) -> torch.Tensor:
        """Handle torch tensor factory functions (zeros, ones, full) with RefTile arguments."""
        func_callable = cast("Callable[..., torch.Tensor]", func)
        if "size" in kwargs:
            size = kwargs["size"]
            kwargs = {**kwargs, "size": _factory_size(size)}
            result = func_callable(*args, **kwargs)
        elif func is torch.full or len(args) == 1:
            size = args[0]
            result = func_callable(_factory_size(size), *args[1:], **kwargs)
        else:
            size = args
            result = func_callable(*(_factory_size(d) for d in args), **kwargs)
        return record_tile_shape(result, size, _Axis.FACTORY, factory=True)

    def _handle_factory_method(
        self,
        args: tuple[object, ...],
        kwargs: dict[str, object],
        method_name: str,
    ) -> torch.Tensor:
        """Handle tensor.new_* factory methods (new_zeros, new_ones, new_full) with RefTile arguments."""
        tensor = cast("torch.Tensor", args[0])
        if "size" in kwargs:
            kwargs = dict(kwargs)
            size = kwargs.pop("size")
            assert len(args) == 1
        else:
            size = args[1]
        method = getattr(tensor, method_name)
        if method_name != "new_full" and len(args) > 2:
            size = args[1:]
            result = method(*(_factory_size(d) for d in size), **kwargs)
        else:
            result = method(_factory_size(size), *args[2:], **kwargs)
        return record_tile_shape(result, size, _Axis.FACTORY, factory=True)

    def _handle_implicit_random_factory(
        self,
        args: tuple[object, ...],
        kwargs: dict[str, object],
        *,
        normal: bool,
    ) -> torch.Tensor:
        from ..language.random_ops import ref_implicit_random
        from ..language.ref_tile import RefTile

        shape: list[int | RefTile]
        if "size" in kwargs:
            shape_arg = kwargs["size"]
            assert not args
        elif len(args) == 1 and isinstance(args[0], (list, tuple, torch.Size)):
            shape_arg = args[0]
        else:
            shape_arg = args

        if isinstance(shape_arg, list):
            shape = cast("list[int | RefTile]", shape_arg)
        else:
            shape = list(cast("tuple[int | RefTile, ...] | torch.Size", shape_arg))
        if _use_native_generator(kwargs.get("generator")):
            # An independent generator does not participate in seed replay.
            kwargs = dict(kwargs)
            kwargs.pop("size", None)
            sizes = [
                d._slice.stop - d._slice.start if isinstance(d, RefTile) else d
                for d in shape
            ]
            factory = cast(
                "Callable[..., torch.Tensor]", torch.randn if normal else torch.rand
            )
            return factory(sizes, **kwargs)

        CompileEnvironment.current().backend.validate_implicit_rng_reference()
        out = kwargs.get("out")
        device = cast("DeviceLikeType | None", kwargs.get("device"))
        default_dtype = torch.float32
        if isinstance(out, torch.Tensor):
            _check_random_output(out, kwargs)
            device = out.device
            default_dtype = out.dtype

        result = ref_implicit_random(
            shape,
            dtype=cast("torch.dtype | None", kwargs.get("dtype")),
            default_dtype=default_dtype,
            device=device,
            requires_grad=kwargs.get("requires_grad", False),
            normal=normal,
        )

        if not isinstance(out, torch.Tensor):
            return result
        if out.shape != result.shape:
            out.resize_(result.shape)
        return out.copy_(result)

    def _handle_implicit_random_like(
        self,
        args: tuple[object, ...],
        kwargs: dict[str, object],
        *,
        normal: bool,
    ) -> torch.Tensor:
        from ..language.random_ops import ref_implicit_random

        if _use_native_generator(kwargs.get("generator")):
            factory = cast(
                "Callable[..., torch.Tensor]",
                torch.randn_like if normal else torch.rand_like,
            )
            return factory(*args, **kwargs)
        CompileEnvironment.current().backend.validate_implicit_rng_reference()

        input_tensor = cast("torch.Tensor", args[0])
        device = cast("DeviceLikeType | None", kwargs.get("device"))
        return ref_implicit_random(
            list(input_tensor.shape),
            dtype=cast("torch.dtype | None", kwargs.get("dtype")),
            default_dtype=input_tensor.dtype,
            device=device,
            requires_grad=kwargs.get("requires_grad", False),
            normal=normal,
        )

    def _unsigned_arithmetic(
        self,
        func: Callable[..., object],
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> torch.Tensor | None:
        """Use signed kernels for operations missing on unsigned offsets.

        Addition and subtraction wrap at the same width. Floor division
        and remainder widen to int64 or use a separate uint64 path.
        Leave other promotions and explicit output buffers to PyTorch.
        """
        from ..language.atomic_ops import _UNSIGNED_BITS

        if kwargs.get("out") is not None:
            return None
        rounded = func in _DIV_WITH_ROUNDING_MODE
        if rounded:
            mode = kwargs.get("rounding_mode", args[2] if len(args) > 2 else None)
            if type(mode) is not str or mode not in ("floor", "trunc"):
                return None
        dtype = None
        first_shape = None
        for value in (*args, *kwargs.values()):
            if rounded and type(value) is str:
                continue
            if type(value) is torch.Tensor:
                if value.dtype not in _UNSIGNED_BITS or (
                    dtype is not None and dtype != value.dtype
                ):
                    return None
                # Tile axes are already aligned. Leave any remaining
                # broadcasting and mixed-width promotion to PyTorch.
                if first_shape is not None and first_shape != value.shape:
                    return None
                first_shape = value.shape
                dtype = value.dtype
            elif value is not None and (
                not isinstance(value, int) or isinstance(value, bool)
            ):
                return None
        if dtype is None:
            return None
        # Prefer native kernels, including any that PyTorch adds.
        try:
            return cast("torch.Tensor", func(*args, **kwargs))
        except NotImplementedError:
            return self._unsigned_fallback(func, args, kwargs, dtype)

    def _unsigned_fallback(
        self,
        func: Callable[..., object],
        args: tuple[object, ...],
        kwargs: dict[str, object],
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        from ..language.atomic_ops import _UNSIGNED_BITS

        divide = func in _UNSIGNED_DIVMOD
        inplace = func in self._inplace_binary_ops or func in (
            torch.Tensor.add_,
            torch.Tensor.sub_,
            torch.Tensor.subtract_,
            torch.Tensor.floor_divide_,
            torch.Tensor.remainder_,
            torch.Tensor.div_,
            torch.Tensor.divide_,
        )

        if divide and dtype == torch.uint64:
            # The argument parser accepts NumPy aliases, and hands
            # __torch_function__ the keywords as the caller spelled them.
            operands = list(args[:2])
            operands.extend(
                kwargs[name]
                for name in ("input", "x", "a", "x1", "other", "x2")
                if name in kwargs
            )
            if len(operands) != 2:
                return None
            lhs, rhs = operands
            if not isinstance(lhs, (torch.Tensor, int)) or not isinstance(
                rhs, (torch.Tensor, int)
            ):
                return None
            result = _uint64_divmod(func, lhs, rhs)
            if inplace:
                assert isinstance(lhs, torch.Tensor)
                return lhs.copy_(result)
            return result

        def signed(value: object) -> object:
            if isinstance(value, torch.Tensor):
                if divide:
                    return value.to(torch.int64)
                return value.view(_UNSIGNED_BITS[value.dtype])
            if divide and isinstance(value, int) and not isinstance(value, bool):
                # PyTorch converts a Python integer into the tensor dtype.
                return value & torch.iinfo(dtype).max
            return value

        result = cast(
            "torch.Tensor",
            func(
                *(signed(value) for value in args),
                **{key: signed(value) for key, value in kwargs.items()},
            ),
        )
        if inplace:
            target = cast("torch.Tensor", args[0])
            if divide:
                target.copy_(result)
            return target
        return result.to(dtype) if divide else result.view(dtype)

    def _handle_binary_op(
        self,
        func: object,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> torch.Tensor:
        """Handle binary operations with shape-based masking for power-of-2 tensors."""
        if len(args) < 2:
            return cast("Callable[..., torch.Tensor]", func)(*args, **kwargs)

        lhs, rhs = args[0], args[1]

        # Skip if either operand is not a tensor (e.g., scalar operations)
        if not (isinstance(lhs, torch.Tensor) and isinstance(rhs, torch.Tensor)):
            return cast("Callable[..., torch.Tensor]", func)(*args, **kwargs)

        if not self._should_handle_binary_op(lhs, rhs):
            return cast("Callable[..., torch.Tensor]", func)(*args, **kwargs)

        # Check if this is an in-place operation
        func_name = getattr(func, "__name__", "")
        is_inplace = (
            func in self._inplace_binary_ops
            or func_name in self._inplace_binary_op_names
        )

        # Create slices that take the minimum size in each dimension
        slices = create_shape_matching_slices(lhs.shape, rhs.shape)

        # Apply the operation on the overlapping region
        result = cast("Callable[..., torch.Tensor]", func)(
            lhs[slices], rhs[slices], *args[2:], **kwargs
        )

        # For in-place ops, the operation already modified lhs, so just return it
        # For out-of-place ops, return the computed result
        return lhs if is_inplace else result

    def _should_handle_binary_op(self, lhs: object, rhs: object) -> bool:
        """Check if binary operation needs special handling.

        Only handle cases where both tensors have the same shape except for
        dimension size differences (for power-of-2 padding). Skip broadcasting
        cases where one dimension is 1.
        """
        if not (isinstance(lhs, torch.Tensor) and isinstance(rhs, torch.Tensor)):
            return False

        if lhs.shape == rhs.shape or len(lhs.shape) != len(rhs.shape):
            return False

        # Check if this is a broadcasting case (any dimension is 1)
        for l_dim, r_dim in zip(lhs.shape, rhs.shape, strict=False):
            if l_dim == 1 or r_dim == 1:
                return False  # Let PyTorch handle broadcasting

        # Only handle shape-based masking for non-broadcasting cases
        return True

    @staticmethod
    def _is_int_tensor(x: object) -> bool:
        return _is_integer_offset(x)

    def _handle_getitem(
        self,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> torch.Tensor:
        """Handle tensor indexing in a device loop: cartesian index tensors
        and out-of-bounds index clamping.  Host code indexes as PyTorch does."""
        tensor = cast("torch.Tensor", args[0])
        indices: Any = args[1]
        context = RefModeContext.current()
        if not context.device_loop_depth:
            # A compiled kernel runs its host code as plain PyTorch.
            return tensor[indices]
        is_tuple = isinstance(indices, tuple)
        index_list = list(indices) if is_tuple else [indices]
        original_index = index_list
        new_axes: list[int] = []
        separate = False
        if any(self._is_int_tensor(idx) for idx in index_list):
            # The layout below takes a slice's dim from its position and
            # keeps index tensors together only with no ``None`` between
            # them.  Without an index tensor, PyTorch lays the result out
            # as compiled code does.
            index_list, new_axes, _, separate = positional_index(
                tensor, index_list, normalize=context.in_device_code
            )
        in_device_code = context.in_device_code
        if in_device_code:
            refuse_index_tensor_past_last_dim(tensor, index_list)
            tensor, index_list = broadcast_singleton_tile_load(tensor, index_list)
            if not separate:
                index_list = enclosed_slice_indices(tensor, index_list)
        indices_list = (
            independent_coordinates(tensor, index_list)
            if separate
            else cartesian_indices(index_list)
        )
        refuse_bool_before_index_tensors(tensor, indices_list)

        dims = entry_dims(tensor, indices_list)
        for position, idx in enumerate(indices_list):
            if self._is_int_tensor(idx):
                size = tensor.size(cast("int", dims[position]))
                indices_list[position] = torch.clamp(idx, min=0, max=size - 1)

        # Keep tiles until the index layout is settled. A bare tile and
        # one in a tuple both become slices before PyTorch sees them.
        index = convert_tile_indices_to_slices(
            tuple(indices_list) if is_tuple else indices_list[0]
        )
        result = with_new_axes(tensor[cast("Any", index)], new_axes)
        if in_device_code:
            return record_tile_load(result, original_index, tensor, copy_view=True)
        return result

    @staticmethod
    def _trim_to_tiles(
        value: torch.Tensor, shape: torch.Size, tile_dims: list[int]
    ) -> torch.Tensor:
        """``value`` without the elements that run past the tiles of a store
        whose tiles became index tensors. ``shape`` is that of the elements
        the store indexes and ``tile_dims`` the tiles' dims of it; a value of
        another size along any other dim is left to be refused."""
        if not tile_dims or value.dim() != len(shape):
            return value
        return value[
            tuple(
                slice(shape[dim]) if dim in tile_dims else slice(None)
                for dim in range(value.dim())
            )
        ]

    def _masked_by_bounds(
        self,
        current: torch.Tensor,
        indices_list: list[object],
        bounds_mask: torch.Tensor,
        value: torch.Tensor,
        tile_dims: list[int],
    ) -> torch.Tensor:
        """The value of a store of ``value`` to the indexed elements
        ``current`` as the handler computed it before the entries of an index
        were matched with the dims they index: ``value`` where the index
        tensors are in bounds, laid out behind the dims of the entries in
        front of the first index tensor, and the stored elements elsewhere.
        It raises where those shapes do not fit."""
        leading = 0
        for idx in indices_list:
            if self._is_int_tensor(idx):
                break
            leading += not isinstance(idx, int)
        trailing = current.dim() - bounds_mask.dim() - leading
        lanes = (1,) * leading + bounds_mask.shape + (1,) * trailing
        return torch.where(
            bounds_mask.view(lanes),
            self._trim_to_tiles(value, current.shape, tile_dims),
            current,
        )

    def _handle_setitem(
        self,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> None:
        """Handle tensor indexed assignment in a device loop: cartesian index
        tensors, and no store for an element whose index is out of bounds.
        Host code assigns as PyTorch does."""
        tensor = cast("torch.Tensor", args[0])
        indices: Any = args[1]
        value: Any = args[2]
        if is_device_load(tensor):
            raise exc.DeviceTensorSubscriptAssignmentNotAllowed(DEVICE_LOAD_NAME)
        context = RefModeContext.current()
        if not context.device_loop_depth:
            # A compiled kernel runs its host code as plain PyTorch.
            tensor[indices] = value
            return
        from ..language.ref_tile import RefTile

        if isinstance(value, RefTile):
            raise exc.IncorrectTileUsage("the value of a store (use tile.index)")
        is_tuple = isinstance(indices, tuple)
        index_list = list(indices) if is_tuple else [indices]
        separate = False
        if context.in_device_code and type(value) is torch.Tensor:
            value = live_operand(value, tensor, index_list)
        if any(self._is_int_tensor(idx) for idx in index_list):
            # As in ``_handle_getitem``; the value loses the dims that the
            # ``None`` entries add.
            index_list, new_axes, rank, separate = positional_index(
                tensor, index_list, normalize=context.in_device_code
            )
            if type(value) is torch.Tensor:
                value = without_new_axes(value, new_axes, rank, refuse=True)
        if context.in_device_code:
            refuse_index_tensor_past_last_dim(
                tensor,
                index_list,
                number_stored=type(value) is not torch.Tensor or value.ndim == 0,
            )
        indices_list = (
            independent_coordinates(tensor, index_list)
            if separate
            else cartesian_indices(
                enclosed_slice_indices(tensor, index_list)
                if context.in_device_code
                else index_list
            )
        )
        refuse_bool_before_index_tensors(tensor, indices_list)
        # The result dims of the tiles that became index tensors: with them,
        # every entry of the index is an integer or takes one dim, in order.
        tile_dims: list[int] = []
        has_tile_slice = False
        result_dim = 0
        layout = _separated_axes(index_list)[0] if separate else []
        for i, (old, new) in enumerate(zip(index_list, indices_list, strict=True)):
            if isinstance(old, RefTile) and type(new) is torch.Tensor:
                tile_dims.append(layout[i][0] if separate else result_dim)
            if isinstance(new, RefTile):
                has_tile_slice = True
                indices_list[i] = new._slice
            if not isinstance(indices_list[i], int):
                result_dim += 1

        # Clamp int-tensor indices and record which were in bounds
        dims = entry_dims(tensor, indices_list)
        bounds_mask: torch.Tensor | None = None
        position_masks: dict[int, torch.Tensor] = {}  # by position in the index
        index_tensors: dict[int, torch.Tensor] = {}  # as given, by position
        for position, idx in enumerate(indices_list):
            if self._is_int_tensor(idx):
                index_tensors[position] = idx
                max_idx = tensor.size(cast("int", dims[position])) - 1
                position_mask = (idx >= 0) & (idx <= max_idx)
                position_masks[position] = position_mask
                bounds_mask = (
                    position_mask
                    if bounds_mask is None
                    else (bounds_mask & position_mask)
                )
                indices_list[position] = torch.clamp(idx, min=0, max=max_idx)

        final_indices = tuple(indices_list) if is_tuple else indices_list[0]
        in_bounds = bool(bounds_mask.all()) if bounds_mask is not None else True
        # Before the entries were matched with the dims they index, an index
        # of integers, slices, tiles and index tensors took the padded copy
        # below for an element out of bounds, and any other index (a
        # ``None``, an ``...``, a mask) kept the masked store whatever its
        # bounds.
        positional = all(
            (isinstance(idx, (int, slice)) and not isinstance(idx, bool))
            or self._is_int_tensor(idx)
            for idx in indices_list
        )
        with_dims = sum(
            self._is_int_tensor(idx) and idx.ndim > 0 for idx in indices_list
        )
        if (
            type(value) is torch.Tensor
            and bounds_mask is not None
            and with_dims > 1
            and (in_bounds or not positional)
        ):
            # Two index tensors with dims: the value is masked by their
            # bounds, laid out behind the dims of the entries in front of the
            # first index tensor, and assigned, as it was before the entries
            # were matched with the dims they index.  Where PyTorch has moved
            # the index tensors' dims from that place (a ``None``, a tile or a
            # slice between two of them that no layout took), or the value
            # has the compiled layout's shape and not PyTorch's, the three do
            # not fit and the store raises, as it did.  Without the two
            # statements such a store wrote other elements.
            masked = self._masked_by_bounds(
                tensor[final_indices], indices_list, bounds_mask, value, tile_dims
            )
            if in_bounds:
                tensor[final_indices] = masked
                return
            # A mixed index with a mask still uses PyTorch's layout.
            # Check its assignment shape before using the padded copy.
            tensor.new_empty(tensor.shape)[final_indices] = masked
        if (
            not in_bounds
            and not positional
            and with_dims > 1
            and type(value) is not torch.Tensor
            and all(position < tensor.ndim for position in index_tensors)
        ):
            # Retain the legacy clamp for unsupported mixed indices (a
            # boolean mask, for example). Integer products, including those
            # separated by a new axis, take the padded copy below.
            clamped = {
                position: torch.clamp(idx, min=0, max=tensor.size(position) - 1)
                for position, idx in index_tensors.items()
            }
            if all(
                bool((idx < tensor.size(cast("int", dims[position]))).all())
                for position, idx in clamped.items()
            ):
                for position, idx in clamped.items():
                    indices_list[position] = idx
                tensor[tuple(indices_list) if is_tuple else indices_list[0]] = value
                return
        if not in_bounds:
            # Store into a copy with one more element along each dim that an
            # index tensor indexes, where the indices out of bounds go, and
            # take the tensor's own elements back.  Clamped onto the edge
            # element instead, whatever they wrote would land on a store to
            # that element.
            padded_dims = {dims[position] for position in position_masks}
            padded = tensor.new_empty(
                [size + (dim in padded_dims) for dim, size in enumerate(tensor.shape)]
            )
            inside = tuple(slice(size) for size in tensor.shape)
            padded[inside] = tensor
            for position, position_mask in position_masks.items():
                indices_list[position] = torch.where(
                    position_mask,
                    indices_list[position],
                    tensor.size(cast("int", dims[position])),
                )
            padded_indices = tuple(indices_list) if is_tuple else indices_list[0]
            if type(value) is torch.Tensor:
                shape = padded[padded_indices].shape
                value = self._trim_to_tiles(value, shape, tile_dims)
                # Broadcast against the indexed elements, as ``torch.where``
                # does for a store in bounds.
                value = value.expand(torch.broadcast_shapes(value.shape, shape))
            padded[padded_indices] = value
            tensor.copy_(padded[inside])
            return

        # Every index is in bounds.
        stored = value
        if (tile_dims or has_tile_slice) and type(value) is torch.Tensor:
            shape = tensor[final_indices].shape
            if has_tile_slice:
                # Preserve the eager clipping of a block to its target slice.
                if value.shape != shape and value.ndim == len(shape):
                    stored = value[create_shape_matching_slices(value.shape, shape)]
            else:
                stored = self._trim_to_tiles(value, shape, tile_dims)

        try:
            tensor[final_indices] = stored
        except RuntimeError as error:
            # A masked assignment may also broadcast a value against
            # a tile and trim the result. Keep the original shape error
            # when that layout does not fit either.
            if type(value) is not torch.Tensor or bounds_mask is None:
                raise
            try:
                masked = self._masked_by_bounds(
                    tensor[final_indices], indices_list, bounds_mask, value, tile_dims
                )
                tensor[final_indices] = masked
            except (RuntimeError, IndexError):
                raise error from None

    def _setup_binary_ops_handling(self) -> None:
        """Initialize binary operation tracking sets and mappings."""
        # Define binary operations and their variants
        binary_op_info = [
            # (torch_func, tensor_method, inplace_method, inplace_name, func_names)
            (torch.add, torch.Tensor.__add__, torch.Tensor.__iadd__, "add_", ["add"]),
            (torch.sub, torch.Tensor.__sub__, torch.Tensor.__isub__, "sub_", ["sub"]),
            (torch.mul, torch.Tensor.__mul__, torch.Tensor.__imul__, "mul_", ["mul"]),
            (
                torch.div,
                torch.Tensor.__truediv__,
                torch.Tensor.__itruediv__,
                "div_",
                ["div", "__truediv__"],
            ),
            (
                torch.floor_divide,
                torch.Tensor.__floordiv__,
                torch.Tensor.__ifloordiv__,
                "floor_divide_",
                ["floordiv", "__floordiv__"],
            ),
            (
                torch.remainder,
                torch.Tensor.__mod__,
                torch.Tensor.__imod__,
                "remainder_",
                ["mod", "__mod__"],
            ),
            (torch.pow, torch.Tensor.__pow__, torch.Tensor.__ipow__, "pow_", ["pow"]),
        ]

        # Build sets from the info
        self._inplace_binary_ops = set()
        self._inplace_binary_op_names = set()
        self._binary_ops = set()
        self._binary_op_names = set()

        for (
            torch_func,
            method,
            inplace_method,
            inplace_name,
            func_names,
        ) in binary_op_info:
            # Add function objects
            self._binary_ops.add(torch_func)
            self._binary_ops.add(method)
            self._binary_ops.add(inplace_method)
            self._inplace_binary_ops.add(inplace_method)

            # Add inplace op string names
            self._inplace_binary_op_names.add(inplace_name)

            # Add all function names
            self._binary_op_names.update(func_names)
            self._binary_op_names.add(method.__name__)
            self._binary_op_names.add(inplace_method.__name__)
            self._binary_op_names.add(inplace_name)
