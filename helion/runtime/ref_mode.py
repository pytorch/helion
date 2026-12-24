from __future__ import annotations

import contextlib
import enum
import functools
import threading
import typing
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Protocol
from typing import cast

import torch
from torch._inductor import inductor_prims
from torch._prims_common import is_integer_dtype
from torch.overrides import BaseTorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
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


def _index_operands(indices: list[Any]) -> list[Any]:
    """Widen integer offsets at the access, after kernel arithmetic.

    PyTorch takes uint8 tensors as masks and rejects integer dtypes
    other than int32 and int64. Keep the existing handling of layouts
    where a conversion can turn an indexing error into the wrong pairs:
    a scalar beside several vectors, or separated multidimensional
    index tensors (KNOWN_GAPS.md).
    """
    positions = _integer_index_tensors(indices)
    result = [*indices]
    for i in positions:
        if type(result[i]) is torch.nn.Parameter:
            result[i] = result[i].detach()
    if len(positions) > 1:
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


def positional_index(
    tensor: torch.Tensor, indices: list[Any], *, normalize: bool = True
) -> tuple[list[Any], list[int], int]:
    """``indices`` with an entry at the position of every dim of ``tensor``
    that it indexes; the dims of the indexed result that its ``None`` entries
    add; and the rank of that result.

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

    After widening integer offsets for PyTorch, an index without
    ``None`` and ``...`` keeps its layout. So does one with a mask,
    a zero-dimensional index tensor or an entry of another type, and one
    whose index tensors neither form a product nor sit at consecutive
    positions, which compiled code does not broadcast against each other.
    """
    from ..language.ref_tile import RefTile

    # A meshgrid that hl.store built from an ambiguous index can come
    # back through the subscript handler as a group of adjacent tensors.
    # Only widen the user's original index, never the reshaped grid.
    if normalize:
        indices = _index_operands(indices)
    if not any(idx is None or idx is Ellipsis for idx in indices):
        return indices, [], 0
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
        return indices, [], 0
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
            if isinstance(idx, int):
                continue
            if type(idx) is not torch.Tensor or cartesian:
                rank += 1
            elif i == tensors[0]:
                rank += len(
                    torch.broadcast_shapes(*(indices[t].shape for t in tensors))
                )
    # The dims that the index leaves without an entry follow.
    return positional, new_axes, rank + tensor.ndim - len(positional)


def _integer_index_tensors(indices: list[Any]) -> list[int]:
    """The positions of the integer index tensors of ``indices``."""
    return [i for i, idx in enumerate(indices) if _is_integer_offset(idx)]


_NONE_BETWEEN_INDEX_TENSORS = (
    "reference mode has no layout for a None between index tensors here (one "
    "has more than one dim, or a zero-dimensional index tensor stands beside "
    "them): compiled code keeps each index tensor's dims in place"
)


def none_between_index_tensors(indices: list[Any]) -> bool:
    """Whether a ``None`` still stands between the first and the last
    integer index tensor of ``indices``, as ``positional_index`` returned
    them, and two of the tensors have dims.

    ``positional_index`` leaves such an index alone: it has no layout for
    index tensors of more than one dim that do not sit next to each other,
    nor for any beside a zero-dimensional one.  A load or a store then
    takes PyTorch's layout, which broadcasts the tensors together and puts
    their dims first, where compiled code keeps each tensor's dims and the
    ``None``'s at their places.  A zero-dimensional index tensor selects
    one element as an integer does, here and in compiled code, so it is
    not one of the two.  It still stands apart from the others for compiled
    code: ``x[row, None, r, c]`` does not broadcast ``r`` with ``c`` there,
    as PyTorch does, so the first and the last are taken over all of them.
    """
    tensors = _integer_index_tensors(indices)
    return sum(indices[i].ndim > 0 for i in tensors) > 1 and any(
        idx is None for idx in indices[tensors[0] : tensors[-1]]
    )


def refuse_none_between_index_tensors(tensor: torch.Tensor, indices: list[Any]) -> None:
    """Raise for an index with a ``None`` between index tensors and no
    layout here (``none_between_index_tensors``) in which the ``None`` puts
    the last index tensor at a position past ``tensor``'s last dim.

    An index tensor took its bound from the dim at its place in the index
    before the entries were matched with the dims they index
    (``entry_dims``), so an index that names every dim raised with a
    ``None`` in front of an index tensor.  Only that index is refused.  One
    whose last index tensor stands at a dim of ``tensor``, with dims left
    behind the index or an integer behind the tensors, took PyTorch's
    layout then and takes it now (KNOWN_GAPS.md,
    ``reference-mode-index-tensors-apart-broadcast-together``): it is right
    where PyTorch's layout is the compiled one, as for a column and a row
    under a store of a number, and a refusal by the index's form would take
    those.
    """
    if none_between_index_tensors(indices) and _past_last_dim(tensor, indices):
        raise IndexError(_NONE_BETWEEN_INDEX_TENSORS)


def _past_last_dim(tensor: torch.Tensor, indices: list[Any]) -> bool:
    """Whether the last integer index tensor of ``indices`` stands at a
    position past ``tensor``'s last dim."""
    tensors = _integer_index_tensors(indices)
    return bool(tensors) and tensors[-1] >= tensor.ndim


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

    ``refuse_none_between_index_tensors`` holds the ``None`` between two
    such tensors.  Two more spellings put an index tensor past the last dim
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
        and not (number_stored and _index_tensors_form_a_product(indices))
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
    (the position, as in ``refuse_none_between_index_tensors``;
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
        if isinstance(idx, bool):
            spread.append(None)
        elif type(idx) is torch.Tensor and idx.dtype == torch.bool:
            spread.extend([idx] * idx.ndim if idx.ndim else [None])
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
    from ..language.ref_tile import RefTile

    dims = entry_dims(tensor, indices)
    found = []
    vector = False
    for position, idx in enumerate(indices):
        if not isinstance(idx, torch.Tensor) or isinstance(idx, RefTile):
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
        # A block-wide value can outlive the loop that created it.
        # A cast can hide its unsigned dtype. Until the interpreter can
        # distinguish a clipped lane from a broadcast dimension, keep
        # PyTorch's original limits on calls that combine these two.
        self.has_partial_tile = False
        self.used_unsigned_fallback = False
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


def _check_keyword_size(size: object) -> None:
    """Protect newly accepted keyword calls from counting padding as data.

    See KNOWN_GAPS.md, ref-eager-partial-tile-size-sums-padding.
    """
    from ..language.ref_tile import RefTile

    if isinstance(size, (list, tuple)) and any(
        isinstance(dim, RefTile)
        and dim._slice.stop - dim._slice.start != dim._block_size
        for dim in size
    ):
        raise NotImplementedError(
            "Eager reference mode cannot use a partial tile in this keyword shape. "
            "Use hl.zeros or hl.full for factories that need the live lanes."
        )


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


_UNSIGNED_ARITHMETIC = _UNSIGNED_DIVMOD | {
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


_VECTOR_REDUCTIONS = {
    torch.sum,
    torch.Tensor.sum,
    torch.amin,
    torch.Tensor.amin,
    torch.amax,
    torch.Tensor.amax,
    torch.mean,
    torch.Tensor.mean,
    torch.prod,
    torch.Tensor.prod,
}
_VECTOR_PRODUCTS = {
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


class _VectorTail:
    """The lone live lane of a one-dimensional tile.

    A length-one load normally broadcasts. For a load clipped to the last
    lane, a product with a block-wide vector retains the tile's validity
    mask at a reduction. Keep the full shape for all other consumers,
    including values carried out of this iteration.
    """

    def __init__(self, tile: RefTile) -> None:
        self.tile = tile
        self.values: WeakIdKeyDictionary = WeakIdKeyDictionary()

    def record(self, value: torch.Tensor) -> None:
        self.values[value] = None if value.is_inference() else value._version

    def contains(self, value: object) -> bool:
        return (
            type(value) is torch.Tensor
            and value in self.values
            and (value.is_inference() or value._version == self.values[value])
        )

    def invalidate(self, target: object) -> None:
        # Inference tensors have no version counter. Watch writes to the
        # result and its views, even if the new values equal the old ones.
        if type(target) is torch.Tensor and target.is_inference():
            for value in list(self.values):
                if torch._C._is_alias_of(target, value):
                    self.values.pop(value, None)

    def product(self, result: object) -> None:
        if (
            type(result) is torch.Tensor
            and result.ndim == 1
            and result.numel() in (1, self.tile._block_size)
        ):
            self.record(result)

    def reduction_input(self, value: object) -> object:
        if (
            type(value) is torch.Tensor
            and self.contains(value)
            and value.shape == (self.tile._block_size,)
        ):
            return value[:1]
        return value


class _InferenceTailWrites(TorchDispatchMode):
    """Let the operator schema identify writes after Python argument binding.

    This covers in-place operators, keyword aliases and sequences of outputs.
    Only needed in an inference-mode tail, where version counters are absent.
    """

    def __init__(self, tails: list[_VectorTail]) -> None:
        super().__init__()
        self.tails = tails

    def __torch_dispatch__(
        self,
        func: torch._ops.OpOverload,
        types: object,
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        kwargs = kwargs or {}
        if isinstance(func, torch._ops.OpOverload) and func._schema.is_mutable:
            for i, arg in enumerate(func._schema.arguments):
                if arg.alias_info is None or not arg.alias_info.is_write:
                    continue
                target = args[i] if i < len(args) else kwargs.get(arg.name)
                for value in tree_leaves(target):
                    for tail in self.tails:
                        tail.invalidate(value)
        return func(*args, **kwargs)


def record_tile_load(value: torch.Tensor, indices: list[object]) -> torch.Tensor:
    # Some callers use the load reference directly, outside a kernel.
    context = getattr(ref_mode_tls, "context", None)
    if context is not None and len(indices) == 1 and type(value) is torch.Tensor:
        for tail in context.func_mode.vector_tails:
            if indices[0] is tail.tile and value.shape == (1,):
                tail.record(value)
    return value


class RefModeTorchFunctionMode(BaseTorchFunctionMode):
    """Torch function mode for Helion ref mode operations."""

    def __init__(self) -> None:
        super().__init__()
        self.vector_tails: list[_VectorTail] = []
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
                for func in [torch.zeros, torch.ones, torch.full]
            },
        }

        # Map method names to their handlers for tensor methods
        self._method_handlers: dict[str, Callable[..., object]] = {
            method: lambda args, kwargs, m=method: self._handle_factory_method(
                args, kwargs, m
            )
            for method in ["new_zeros", "new_ones", "new_full"]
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

        if not self.vector_tails or not RefModeContext.current().in_device_code:
            return self._dispatch(func, types, args, kwargs)

        if func in _VECTOR_REDUCTIONS or (
            func in (torch.min, torch.max, torch.Tensor.min, torch.Tensor.max)
            and len(args) <= 1
            and not any(key in kwargs for key in ("other", "x2", "dim", "axis"))
        ):
            for tail in self.vector_tails:
                if args:
                    args = (tail.reduction_input(args[0]), *args[1:])
                else:
                    kwargs = {
                        key: tail.reduction_input(value)
                        if key in ("input", "x", "a", "x1")
                        else value
                        for key, value in kwargs.items()
                    }

        # The result can overwrite one of its operands. Capture the
        # operands' masks before the write invalidates them. A buffer
        # passed only as out= contributes no lanes of its own.
        product_tails = []
        if func in _VECTOR_PRODUCTS:
            operands = [*args, *(v for k, v in kwargs.items() if k != "out")]
            product_tails = [
                tail
                for tail in self.vector_tails
                if any(tail.contains(v) for v in operands)
            ]
        if torch.is_inference_mode_enabled():
            with _InferenceTailWrites(self.vector_tails):
                result = self._dispatch(func, types, args, kwargs)
        else:
            result = self._dispatch(func, types, args, kwargs)
        for tail in product_tails:
            tail.product(result)
        return result

    def _dispatch(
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
                        if func is torch.reshape:
                            _check_keyword_size(kwargs.get("shape"))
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

    def _handle_size_arg_method(
        self, args: tuple[object, ...], kwargs: dict[str, object], method_name: str
    ) -> torch.Tensor:
        """Handle tensor methods that take size arguments (expand, view, reshape)."""
        tensor = cast("torch.Tensor", args[0])

        if method_name == "reshape":
            # reshape can take shape as multiple positional args or as a single tuple/list
            # e.g., tensor.reshape(2, 3) or tensor.reshape((2, 3))
            if "shape" in kwargs:
                # Handle kwargs case: tensor.reshape(shape=(2, 3))
                shape = convert_size_arg(kwargs["shape"])
                kwargs = dict(kwargs)  # Make a copy to avoid modifying the original
                kwargs["shape"] = shape
                return torch.reshape(tensor, **kwargs)  # type: ignore[arg-type]
            # Handle positional args case
            sizes = args[1:]
            new_sizes = convert_size_arg(sizes)
            method = getattr(tensor, method_name)
            assert isinstance(new_sizes, list)
            return method(*new_sizes, **kwargs)

        # view/expand take sizes as positional args
        sizes = args[1:]
        new_sizes = convert_size_arg(sizes)
        method = getattr(tensor, method_name)
        assert isinstance(new_sizes, list)
        return method(*new_sizes, **kwargs)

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
            _check_keyword_size(size)
            kwargs = {**kwargs, "size": convert_size_arg(size)}
            return func_callable(*args, **kwargs)
        return func_callable(convert_size_arg(args[0]), *args[1:], **kwargs)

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
        size = convert_size_arg(size)
        method = getattr(tensor, method_name)
        extra_args = args[2:]
        return method(size, *extra_args, **kwargs)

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
                # A short operand can be a partially loaded tile next
                # to a full accumulator. Neither clipping nor broadcasting
                # that pair is safe. Retain the existing behavior.
                if first_shape is not None and first_shape != value.shape:
                    return None
                first_shape = value.shape
                dtype = value.dtype
            elif value is not None and type(value) is not int:
                return None
        context = RefModeContext.current()
        if dtype is None or context.has_partial_tile:
            return None
        # Preserve working native kernels, including any that PyTorch
        # adds in the future. Only missing ones need the tail guard.
        try:
            return cast("torch.Tensor", func(*args, **kwargs))
        except NotImplementedError:
            context.used_unsigned_fallback = True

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
            if divide and type(value) is int:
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
        if any(self._is_int_tensor(idx) for idx in index_list):
            # The layout below takes a slice's dim from its position and
            # keeps index tensors together only with no ``None`` between
            # them.  Without an index tensor, PyTorch lays the result out
            # as compiled code does.
            index_list, new_axes, _ = positional_index(
                tensor, index_list, normalize=context.in_device_code
            )
        in_device_code = context.in_device_code
        if in_device_code:
            refuse_none_between_index_tensors(tensor, index_list)
            refuse_index_tensor_past_last_dim(tensor, index_list)
            tensor, index_list = broadcast_singleton_tile_load(tensor, index_list)
            index_list = enclosed_slice_indices(tensor, index_list)
        indices_list = cartesian_indices(index_list)
        refuse_bool_before_index_tensors(tensor, indices_list)

        dims = entry_dims(tensor, indices_list)
        for position, idx in enumerate(indices_list):
            if self._is_int_tensor(idx):
                size = tensor.size(cast("int", dims[position]))
                indices_list[position] = torch.clamp(idx, min=0, max=size - 1)

        result = with_new_axes(
            tensor[tuple(indices_list) if is_tuple else indices_list[0]], new_axes
        )
        if in_device_code:
            return record_tile_load(device_load(result), original_index)
        return result

    @staticmethod
    def _trim_to_tiles(
        value: torch.Tensor, shape: torch.Size, tile_dims: list[int]
    ) -> torch.Tensor:
        """``value`` without the elements that run past the tiles of a store
        whose tiles became index tensors, as a store to tiles drops them
        (``RefTile._handle_setitem``).  ``shape`` is that of the elements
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

        is_tuple = isinstance(indices, tuple)
        index_list = list(indices) if is_tuple else [indices]
        if any(self._is_int_tensor(idx) for idx in index_list):
            # As in ``_handle_getitem``; the value loses the dims that the
            # ``None`` entries add.
            index_list, new_axes, rank = positional_index(
                tensor, index_list, normalize=context.in_device_code
            )
            if type(value) is torch.Tensor:
                value = without_new_axes(value, new_axes, rank, refuse=True)
        if context.in_device_code:
            refuse_none_between_index_tensors(tensor, index_list)
            refuse_index_tensor_past_last_dim(
                tensor,
                index_list,
                number_stored=type(value) is not torch.Tensor or value.ndim == 0,
            )
        indices_list = cartesian_indices(
            enclosed_slice_indices(tensor, index_list)
            if context.in_device_code
            else index_list
        )
        refuse_bool_before_index_tensors(tensor, indices_list)
        # The result dims of the tiles that became index tensors: with them,
        # every entry of the index is an integer or takes one dim, in order.
        tile_dims: list[int] = []
        result_dim = 0
        for old, new in zip(index_list, indices_list, strict=True):
            if isinstance(old, RefTile) and type(new) is torch.Tensor:
                tile_dims.append(result_dim)
            if not isinstance(new, int):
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
            (isinstance(idx, (int, slice, RefTile)) and not isinstance(idx, bool))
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
            # An index out of bounds: the two statements are run for their
            # exception only.  Such a store raised, and the padded copy below
            # would write PyTorch's layout for it (the pairs of two index
            # tensors' elements where compiled code writes their product:
            # KNOWN_GAPS.md,
            # reference-mode-index-tensors-apart-broadcast-together), so the
            # failure is kept.  Whether the assignment raises depends on
            # shapes alone, the indices being clamped, so it is made to an
            # empty tensor of the target's shape.  A store that does not
            # raise goes through the padded copy all the same: assigned at
            # the clamped indices, an index out of bounds would write the old
            # element over the store of an index in bounds that names it.
            tensor.new_empty(tensor.shape)[final_indices] = masked
        if (
            not in_bounds
            and not positional
            and with_dims > 1
            and type(value) is not torch.Tensor
            and all(position < tensor.ndim for position in index_tensors)
        ):
            # A number through two index tensors with dims in an index that
            # still holds a ``None``, an ``...`` or a mask, with an element
            # out of bounds.  Before the entries were matched with the dims
            # they index, such an index did not take the padded copy: the
            # number was stored at the clamped indices, each index tensor
            # clamped to the dim at its POSITION in the index.  That store
            # is kept where it ran (no index tensor at a position past the
            # last dim, where the clamp raised, and every clamped index
            # inside the dim it indexes, where the assignment raised), the
            # clamp to the wrong dim included, because stores that are
            # right through it are wrong through the padded copy: the pair
            # out of bounds, clamped, names an element that compiled code
            # writes.  Other stores are wrong through it that the padded copy
            # has right; which of the two a number takes here is an open
            # decision (KNOWN_GAPS.md,
            # reference-mode-index-tensors-apart-broadcast-together, with a
            # store of each kind).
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
        if tile_dims and type(value) is torch.Tensor:
            shape = tensor[final_indices].shape
            stored = self._trim_to_tiles(value, shape, tile_dims)

        try:
            tensor[final_indices] = stored
        except RuntimeError as error:
            # A tensor, through at most one index tensor with dims, of a
            # shape that the indexed elements do not take.  Before the
            # entries were matched with the dims they index, the handler
            # stored the value masked by the index tensors' bounds
            # (``_masked_by_bounds``): the mask broadcasts it against the
            # indexed elements, and a tile in the index cuts the result
            # (``out[r[:, None], tile, row] = torch.full([tile_r, tile], 5)``
            # for a column ``r``).  That store is taken only where the one
            # above raises its shape error, which it does before it writes,
            # and where the masked one raises as well, the error above
            # stands.  What the masked store wrote wrongly it writes wrongly
            # again: a value that varies along the column's dim is stored by
            # its first row (KNOWN_GAPS.md,
            # reference-mode-index-tensors-apart-broadcast-together).  That
            # such a store had become an exception is a gain given up here:
            # its shapes are those of a value that is constant along that
            # dim, which is stored right.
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
