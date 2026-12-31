from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from torch.fx import has_side_effect

from .. import exc
from .._compiler.ast_extension import expr_from_string
from .._compiler.compile_environment import CompileEnvironment
from .._compiler.compile_environment import FixedBlockSizeSource
from .._compiler.indexing_strategy import SubscriptIndexing
from .._compiler.indexing_strategy import is_block_size_index
from .._compiler.utils import normalize_index_slices
from . import _decorators
from .stack_tensor import StackTensor
from .tile_ops import tile_index

if TYPE_CHECKING:
    import ast
    from collections.abc import Callable
    from collections.abc import Sequence

    from .._compiler.inductor_lowering import CodegenState
    from .._compiler.type_info import TypeInfo
    from .._compiler.variable_origin import Origin

# TileBeginWithOffset removed - using TileBeginWithOffsetPattern instead

__all__ = ["load", "store"]

log = logging.getLogger(__name__)


@has_side_effect
@_decorators.api(tiles_as_sizes=True, allow_host_tensor=True)
def store(
    tensor: torch.Tensor | StackTensor,
    index: list[object],
    value: torch.Tensor | torch.SymInt | float,
    extra_mask: torch.Tensor | None = None,
) -> None:
    """Store a value to a tensor using a list of indices.

    This function is equivalent to `tensor[index] = value` but allows
    setting `extra_mask=` to mask elements beyond the default masking
    based on the hl.tile range.

    Args:
        tensor: The tensor to store to. A stack tensor is taken by the call
            under CuTe alone (``Backend.takes_stack_tensor_store_calls``),
            and not in a kernel that ``torch.compile`` captures; where a
            backend supports stack tensors, ``tensors[index] = value`` is
            the spelling of a store through one without an ``extra_mask``.
            Memory that a kernel stores through a stack tensor must not be
            memory that it loads or stores through another tensor, through
            another stack tensor, or through the same stack tensor at other
            indices: a store through a stack tensor is not ordered against
            such accesses
        index: The indices to use to index into the tensor
        value: The value to store
        extra_mask: The extra mask (beyond automatic tile bounds masking) to apply to the tensor
    Returns:
        None
    """
    raise exc.NotInsideKernel


@_decorators.prepare_args(store)
def _(
    tensor: torch.Tensor | StackTensor,
    index: list[object],
    value: torch.Tensor | torch.SymInt | float,
    extra_mask: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor | tuple,
    list[object],
    torch.Tensor | torch.SymInt | float | int,
    torch.Tensor | None,
]:
    from .tile_proxy import Tile

    if isinstance(value, torch.Tensor) and value.dtype != tensor.dtype:
        value = value.to(tensor.dtype)
    index = Tile._tiles_to_sizes_for_index(index)

    if isinstance(tensor, StackTensor):
        index = normalize_index_slices(tensor.tensor_like.shape, index)
        return (tuple(tensor), index, value, extra_mask)

    if isinstance(tensor, torch.Tensor):
        index = normalize_index_slices(tensor.shape, index)
        return (tensor, index, value, extra_mask)

    raise NotImplementedError(f"Cannot store to type: {type(tensor)}")


@_decorators.register_fake(store)
def _(
    tensor: torch.Tensor | tuple[object, ...],
    index: list[object],
    value: torch.Tensor | torch.SymInt | float,
    extra_mask: torch.Tensor | None = None,
) -> None:
    # Allocate the reduction dims of full slices as ``tensor[index] = value``
    # and ``hl.load`` do, so the slots of the store have blocks to address
    # them by.
    if isinstance(tensor, torch.Tensor):
        target = tensor
    elif CompileEnvironment.current().backend.takes_stack_tensor_store_calls:
        # The pair of a stack tensor.  A subscript on a ``StackTensor`` raises
        # outside the device IR, so take ``tensor_like`` by unpacking, as the
        # load's fake does.
        target, _dev_ptrs = tensor
    else:
        # A backend that does not take the call keeps the statement it has
        # always run here: of the pair that ``tensors[index] = value`` hands
        # over it takes ``tensor_like``; of a stack tensor that the call
        # hands over, the subscript raises ``NotInsideKernel``.
        target = tensor[0]
    assert isinstance(target, torch.Tensor)
    # A store has no result, and what a subscript's lanes make of it is
    # each lowering's, config by config.  Not where two 1-D index tensors
    # are one tile's behind a first one that stands again: the tile's block
    # indexes against itself at every block size, in a store as in a load.
    CompileEnvironment.current().refuse_repeated_first_indexer_beside_one_tile_at_two_dims(
        index
    )
    SubscriptIndexing.compute_shape(target, index)
    return None


def _check_store_call_on_stack_tensor(
    tensor: TypeInfo,
    index: TypeInfo,
    value: TypeInfo,
    extra_mask: TypeInfo | None = None,
    *,
    origin: Origin,
) -> None:
    """What ``hl.store`` takes on a stack tensor, for a backend that takes
    the call."""
    from .._compiler.type_info import LiteralType
    from .._compiler.type_info import SequenceType
    from .._compiler.type_info import StackTensorType
    from .._compiler.type_info import SymIntType

    if not isinstance(tensor, StackTensorType):
        return
    # Of its value the call takes what ``tensors[index] = value`` takes, by
    # that form's own rule: a tensor of the stack's rank, as the rule counts
    # it, or a number.  The call adds the ``extra_mask`` and nothing else.
    # (The fake sees both spellings again when the device IR is traced, with
    # every tile of the subscript as its block size: there an index the
    # kernel writes as ``tile.block_size``, which the rule counts as a
    # number, cannot be told from the tile.)
    tensor.propagate_setitem(index, value, origin)
    masked = extra_mask is not None and not (
        isinstance(extra_mask, LiteralType) and extra_mask.value is None
    )
    if masked and any(
        isinstance(key, SymIntType) and is_block_size_index(key.value)
        for key in (index.unpack() if isinstance(index, SequenceType) else [index])
    ):
        # ``tensors[tile.block_size] = value`` binds, and its store is the
        # tile's.  A store under a mask has no such form to keep: it is not
        # let into the two readings of one index.  Only a tile's block size
        # has two: a grid index, ``tile.begin`` and ``tile.id`` are
        # coordinates to both.
        raise exc.TypeInferenceError(
            "hl.store through a stack tensor under an extra_mask takes no "
            "tile's block size as an index: the store's rule counts "
            "tile.block_size as a number, and the device IR reads it as the "
            "tile. Index by the tile"
        )


def _gated_store_types(by_fake: Callable[..., TypeInfo]) -> Callable[..., TypeInfo]:
    """The store's type propagation: ``by_fake``, the one ``register_fake``
    gave it, behind the check of a call that holds a stack tensor where the
    backend takes that call.  Every other call, and every call of another
    backend, passes its arguments through as they are."""

    def store_types(*args: TypeInfo, origin: Origin, **kwargs: TypeInfo) -> TypeInfo:
        from .._compiler.type_info import StackTensorType

        if CompileEnvironment.current().backend.takes_stack_tensor_store_calls and any(
            isinstance(arg, StackTensorType) for arg in (*args, *kwargs.values())
        ):
            _check_store_call_on_stack_tensor(*args, origin=origin, **kwargs)
        return by_fake(*args, origin=origin, **kwargs)

    return store_types


def _registered_type_function(api_function: object) -> Callable[..., TypeInfo]:
    assert _decorators.is_api_func(api_function)
    type_function = api_function._type_function
    assert type_function is not None
    return type_function


_decorators.type_propagation(store)(
    _gated_store_types(_registered_type_function(store))
)


def _record_pad_info(
    state: CodegenState,
    tensor: torch.Tensor,
    tensor_dim: int,
    block_id: int,
    extra_pad: int = 0,
) -> None:
    """Record a block transfer that may need host-side padding.

    *extra_pad* accounts for non-zero loop begins: 0 when the loop starts
    at offset 0, ``begin % block_size`` for a constant begin, or
    ``block_size - 1`` for a data-dependent begin.

    Every block_id that tiles the dim is kept: two inner loops can tile the
    same dim with different block sizes, and the pad must cover both.
    """
    pad_info = state.device_function.pallas_pad_info
    blocks = pad_info.setdefault(id(tensor), {}).setdefault(tensor_dim, {})
    blocks[block_id] = max(blocks.get(block_id, 0), extra_pad)


def _ref_broadcast_indices(
    tensor: torch.Tensor, index: list[object]
) -> list[object] | None:
    """``index`` with every tile, slice and index tensor expanded to the shape
    of the indexed result, when its index tensors broadcast; else None.

    Compiled code broadcasts the index tensors of consecutive positions
    against each other unless all are one-dimensional (the Cartesian product
    the callers build for every other index).  The dims of their common shape
    sit where the first of them is; a tile or slice keeps a dim of its own
    (the layout ``atomic_ops._ref_lane_coords`` gives the atomics).
    """
    from ..runtime.ref_mode import slice_indices
    from .ref_tile import RefTile

    block = {
        i: idx
        for i, idx in enumerate(index)
        if isinstance(idx, torch.Tensor) and not isinstance(idx, RefTile)
    }
    if (
        # An entry of another kind does not index the dim at its position.
        not all(isinstance(idx, (torch.Tensor, slice, int)) for idx in index)
        # An index tensor beside integers alone needs no layout.
        or sum(not isinstance(idx, int) for idx in index) < 2
        or not any(idx.ndim > 1 for idx in block.values())
        or list(block) != list(range(min(block), max(block) + 1))
    ):
        return None
    indices = slice_indices(
        tensor, [idx.index if isinstance(idx, RefTile) else idx for idx in index]
    )
    tensors = {i: idx for i, idx in enumerate(indices) if isinstance(idx, torch.Tensor)}
    block_ndim = max(idx.ndim for idx in block.values())
    trailing = 0  # result dims after those of the index tensor
    for i in reversed(tensors):
        # Broadcasting aligns the last dims.
        tensors[i] = tensors[i].reshape(tensors[i].shape + (1,) * trailing)
        if i not in block:
            trailing += 1
        elif i == min(block):
            trailing += block_ndim
    grids = torch.broadcast_tensors(*tensors.values())
    for i, grid in zip(tensors, grids, strict=True):
        indices[i] = grid
    return indices


def _ref_layout_indices(
    tensor: torch.Tensor, index: list[object], indices: list[object]
) -> list[object]:
    """``indices``, the ``index`` of an ``hl.load`` or ``hl.store`` with its
    tiles as index tensors, with two or more index tensors expanded to the
    shape of the indexed result: broadcast as compiled code does
    (``_ref_broadcast_indices``) or, for any other index, as their Cartesian
    product."""
    from ..runtime.ref_mode import index_tensors_of_one_dtype

    positions = [i for i, idx in enumerate(indices) if isinstance(idx, torch.Tensor)]
    if len(positions) < 2:
        return indices
    broadcast = _ref_broadcast_indices(tensor, index)
    if broadcast is not None:
        return broadcast
    grids = torch.meshgrid(
        # pyrefly: ignore [bad-argument-type]
        *index_tensors_of_one_dtype([indices[i] for i in positions]),
        indexing="ij",
    )
    for i, grid in zip(positions, grids, strict=False):
        indices[i] = grid
    return indices


# TODO(joydddd): Add support for stack tensor in ref mode.
@_decorators.ref(store)
def _(
    tensor: torch.Tensor,
    index: list[object],
    value: torch.Tensor | torch.SymInt | float,
    extra_mask: torch.Tensor | None = None,
) -> None:
    from ..runtime.ref_mode import DEVICE_LOAD_NAME
    from ..runtime.ref_mode import enclosed_slice_indices
    from ..runtime.ref_mode import is_device_load
    from ..runtime.ref_mode import positional_index
    from ..runtime.ref_mode import refuse_none_beside_zero_dim_index_tensor
    from ..runtime.ref_mode import slice_indices
    from ..runtime.ref_mode import without_new_axes
    from ..runtime.ref_mode import zero_dim_indices_as_integers
    from ..runtime.ref_mode import zero_dim_indices_under_a_mask
    from .ref_tile import RefTile

    if is_device_load(tensor):
        raise exc.DeviceTensorSubscriptAssignmentNotAllowed(DEVICE_LOAD_NAME)

    refuse_none_beside_zero_dim_index_tensor(tensor, list(index))
    index = list(index)
    # A 0-d index tensor beside tiles, slices and integers is the integer it
    # holds, ahead of the layout of the index tensors: it takes no dim.
    masked_out = False
    if extra_mask is None:
        index = zero_dim_indices_as_integers(tensor, index)
    else:
        # Under a mask a 0-d index outside its dim is an element out of
        # range: the masked store leaves it out, as the masked load reads it
        # as masked.
        index, masked_out = zero_dim_indices_under_a_mask(tensor, index)
    # What follows matches an entry with the dim at its position: a None
    # leaves the index, and its dim the value and the mask.
    index, new_axes, rank = positional_index(tensor, index)
    if isinstance(value, torch.Tensor):
        value = without_new_axes(value, new_axes, rank, refuse=True)
    if extra_mask is not None:
        extra_mask = without_new_axes(extra_mask, new_axes, rank)
        # A mask with dims of one element ahead of the stored elements' is
        # taken without them, as an assignment takes its value and as
        # compiled code takes the mask.
        region_rank = rank - len(new_axes)
        while extra_mask.dim() > region_rank and extra_mask.size(0) == 1:
            extra_mask = extra_mask.squeeze(0)
        if masked_out:
            extra_mask = torch.zeros_like(extra_mask)

    # Normalize indices and identify tensor indices
    indices = [idx.index if isinstance(idx, RefTile) else idx for idx in index]
    if extra_mask is not None:
        indices = slice_indices(tensor, indices)
    else:
        indices = enclosed_slice_indices(tensor, indices)
    # Handle broadcasting for multiple tensor indices
    indices = _ref_layout_indices(tensor, index, indices)

    if extra_mask is not None:
        mask = extra_mask.to(torch.bool)

        # Check bounds for tensor indices
        for i, idx in enumerate(indices):
            if isinstance(idx, torch.Tensor):
                mask = mask & (idx >= 0) & (idx < tensor.shape[i])
        if isinstance(value, torch.Tensor):
            # A value with dims of one element ahead of the stored elements'
            # is taken without them, like the mask above and as compiled
            # code takes the value (``flags[row, :, :] + 1`` beside
            # ``out[tile]``): it is indexed with the mask below.  The stored
            # elements have the dims of the mask, which the index tensors
            # have broadcast to theirs, and the dims that the index leaves
            # without an entry.
            stored_rank = mask.dim() + tensor.dim() - len(indices)
            while value.dim() > stored_rank and value.size(0) == 1:
                value = value.squeeze(0)
        mask_count = int(mask.sum().item())
        if mask_count == 0:
            return

        # Use index_put_ for masked stores
        valid_indices = []
        for idx in indices:
            if isinstance(idx, torch.Tensor):
                valid_indices.append(idx[mask].long())
            else:
                idx_val = int(idx) if isinstance(idx, torch.SymInt) else idx
                valid_indices.append(
                    # pyrefly: ignore [no-matching-overload]
                    torch.full(
                        (mask_count,), idx_val, dtype=torch.long, device=tensor.device
                    )
                )

        if isinstance(value, torch.Tensor):
            if value.shape[: mask.ndim] != mask.shape:
                # The value broadcasts to the indexed elements.
                value = value.expand(mask.shape + value.shape[mask.ndim :])
            values = value[mask]
        else:
            val = int(value) if isinstance(value, torch.SymInt) else value
            values = torch.full(
                (mask_count,), val, dtype=tensor.dtype, device=tensor.device
            )

        # Check for duplicate indices - this is undefined behavior in Triton
        if valid_indices:
            stacked = torch.stack(valid_indices, dim=1)
            unique_count = stacked.unique(dim=0).size(0)
            if unique_count < stacked.size(0):
                raise exc.DuplicateStoreIndicesError(
                    "hl.store with duplicate indices has undefined behavior in compiled mode. "
                    "The order in which values are written to the same memory location is "
                    "non-deterministic and may vary between Triton versions and backends."
                )

        tensor.index_put_(tuple(valid_indices), values, accumulate=False)
        return

    # Simple assignment
    tensor[tuple(indices)] = (  # pyrefly: ignore[unsupported-operation]
        int(value) if isinstance(value, torch.SymInt) else value
    )


@_decorators.api(tiles_as_sizes=True, allow_host_tensor=True)
def load(
    tensor: torch.Tensor | StackTensor,
    index: list[object],
    extra_mask: torch.Tensor | None = None,
    eviction_policy: str | None = None,
) -> torch.Tensor:
    """Load a value from a tensor using a list of indices.

    This function is equivalent to `tensor[index]` but allows
    setting `extra_mask=` to mask elements beyond the default masking
    based on the hl.tile range. It also accepts an optional
    `eviction_policy` which is forwarded to the underlying Triton `tl.load`
    call to control the cache eviction behavior (e.g., "evict_last").

    Args:
        tensor: The tensor / stack tensor to load from
        index: The indices to use to index into the tensor
        extra_mask: The extra mask (beyond automatic tile bounds masking) to apply to the tensor
        eviction_policy: Optional Triton load eviction policy to hint cache behavior
    Returns:
        torch.Tensor: The loaded value
    """
    raise exc.NotInsideKernel


@_decorators.prepare_args(load)
def _(
    tensor: torch.Tensor | StackTensor,
    index: list[object],
    extra_mask: torch.Tensor | None = None,
    eviction_policy: str | None = None,
) -> tuple[torch.Tensor | tuple, list[object], torch.Tensor | None, str | None]:
    from .tile_proxy import Tile

    index = Tile._tiles_to_sizes_for_index(index)
    if isinstance(tensor, StackTensor):
        index = normalize_index_slices(tensor.tensor_like.shape, index)
        return (tuple(tensor), index, extra_mask, eviction_policy)
    assert isinstance(tensor, torch.Tensor)
    index = normalize_index_slices(tensor.shape, index)
    return (tensor, index, extra_mask, eviction_policy)


def coordinate_view_mask(
    index: Sequence[object], dims: Sequence[int | torch.SymInt]
) -> bool:
    """A vector mask selects coordinates before inserting axes. A mask
    with several axes broadcasts against the view. This decision must
    stay the same on partial tiles, even when only a single row is live.
    """
    return len(index) > 1 and len(dims) > 1


def _singleton_extent(env: CompileEnvironment, size: int | torch.SymInt) -> bool:
    if env.known_equal(size, 1):
        return True
    block = env.get_block_id(size)
    if block is None:
        return False
    source = env.block_sizes[block].block_size_source
    return isinstance(source, FixedBlockSizeSource) and env.known_equal(source.value, 1)


@_decorators.register_fake(load)
def _(
    tensor: torch.Tensor | tuple[object, ...],
    index: list[object],
    extra_mask: torch.Tensor | None = None,
    eviction_policy: str | None = None,
) -> torch.Tensor:
    if isinstance(tensor, torch.Tensor):
        target_shape = SubscriptIndexing.result_shape(tensor, index)
        env = CompileEnvironment.current()
        env.backend.process_fake_tensor_load(tensor, index)
        if (
            isinstance(extra_mask, torch.Tensor)
            and tensor.ndim == 1
            and len(index) > 1
            and all(
                key is None or isinstance(key, slice) and key == slice(None)
                for key in index
            )
            and coordinate_view_mask(index, extra_mask.shape)
        ):
            # Lowering broadcasts the mask against the *view*. Reducing
            # such a dimension must see its actual lanes at trace time.
            offset = extra_mask.ndim - len(index)
            target_shape = [
                extra_mask.shape[i + offset]
                if i + offset >= 0
                and (key is None or _singleton_extent(env, extent))
                and not _singleton_extent(env, extra_mask.shape[i + offset])
                else extent
                for i, (key, extent) in enumerate(zip(index, target_shape, strict=True))
            ]
        return env.new_index_result(tensor, target_shape)
    if isinstance(tensor, tuple):
        tensor_like, dev_ptrs = tensor
        assert isinstance(tensor_like, torch.Tensor)
        assert isinstance(dev_ptrs, torch.Tensor)
        tensor_shape = SubscriptIndexing.result_shape(tensor_like, index)
        target_shape = list(dev_ptrs.size()) + tensor_shape
        return tensor_like.new_empty(target_shape)
    raise NotImplementedError(f"Unsupported tensor type: {type(tensor)}")


def is_tile_index_load(node: torch.fx.Node) -> bool:
    """A subscript on the coordinate vector reads registers, not memory."""
    tensor = node.args[0]
    return (
        isinstance(tensor, torch.fx.Node)
        and tensor.op == "call_function"
        and tensor.target is tile_index
    )


def _maybe_materialize_tile_index_load(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
) -> ast.AST | None:
    """If this load is on a ``tile.index`` value (e.g. ``tile_m.index[:, None]``),
    emit the inline ``indices_<bid>[<sub>]`` expression and return it.
    Returns ``None`` otherwise.

    ``tile.index`` tensors are synthesized inside the kernel — they aren't
    registered in ``tensor_to_origin`` — so the regular load path's
    ``tensor_arg`` lookup would ``KeyError``.  Supported subscript entries
    are ``None`` (new axis) and ``slice(None)`` (full slice).
    """
    if state.fx_node is None or not is_tile_index_load(state.fx_node):
        return None

    env = CompileEnvironment.current()
    block_id = env.get_block_id(tensor.size(0))
    assert block_id is not None
    base_var = state.codegen.index_var(block_id)

    parts = []
    for idx in subscript:
        if idx is None:
            parts.append("None")
        elif idx == slice(None):
            parts.append(":")
        else:
            raise AssertionError(f"Unexpected index type in tile_index load: {idx}")
    return expr_from_string(f"{base_var}[{', '.join(parts)}]")


@_decorators.get_masked_value(load)
def _(node: torch.fx.Node) -> int | None:
    # A coordinate view also holds indices outside the logical extent.
    # A reduction must keep its own padding mask for these lanes.
    if is_tile_index_load(node):
        return None
    mask = node.args[2] if len(node.args) > 2 else None
    tensor = node.args[0]
    if (
        isinstance(mask, torch.fx.Node)
        and isinstance(tensor, torch.fx.Node)
        and isinstance(arg := tensor.meta.get("val"), torch.Tensor)
        and arg.ndim == 1
        and isinstance(index := node.args[1], (tuple, list))
        and isinstance(pred := mask.meta.get("val"), torch.Tensor)
        and coordinate_view_mask(index, pred.shape)
        and all(
            key is None or isinstance(key, slice) and key == slice(None)
            for key in index
        )
    ):
        # An axis selected only by the caller's mask need not be zero in
        # the padding lanes of the corresponding tile.
        return None
    return 0


def _ref_gather_source(
    tensor: torch.Tensor, index: list[object]
) -> tuple[torch.Tensor, list[object], bool]:
    """The tensor and the index a masked load gathers through, and whether an
    integer of ``index`` addresses an empty dim of ``tensor``.

    An index tensor or an integer into an empty dim is out of bounds at every
    element, so the load masks every element it reads, but the gather that the
    mask selects from needs an element to read in that dim: the source is then
    zeros with each such dim widened to one, and an integer into it reads its
    only element.
    """
    shape = list(tensor.shape)
    index = list(index)
    integer_out = False
    for d, idx in enumerate(index):
        if d < len(shape) and shape[d] == 0 and isinstance(idx, (torch.Tensor, int)):
            shape[d] = 1
            if not isinstance(idx, torch.Tensor):
                index[d] = 0
                integer_out = True
    if shape == list(tensor.shape):
        return tensor, index, False
    return tensor.new_zeros(shape), index, integer_out


def _ref_live_load_mask(
    mask: torch.Tensor,
    tensor: torch.Tensor,
    index: list[object],
    broadcast: list[object] | None,
) -> torch.Tensor:
    """Clip a block-sized mask to the lanes the tiles actually load.

    Align the mask from the right, skipping implicit trailing slices. As
    in _ref_broadcast_indices, a group of broadcast indices contributes
    its common rank once. Otherwise each non-integer takes one axis.
    """
    from .ref_tile import RefTile

    axis = mask.ndim - (tensor.ndim - len(index))
    group_rank = 0
    if broadcast is not None:
        group_rank = max(
            idx.ndim
            for idx in index
            if isinstance(idx, torch.Tensor) and not isinstance(idx, RefTile)
        )
    for idx in reversed(index):
        if axis <= 0:
            break
        if isinstance(idx, int):
            continue
        if (
            broadcast is not None
            and isinstance(idx, torch.Tensor)
            and not isinstance(idx, RefTile)
        ):
            axis -= group_rank
            group_rank = 0
            continue
        axis -= 1
        if isinstance(idx, RefTile) and mask.size(axis) == idx._block_size:
            live = idx._slice.stop - idx._slice.start
            if live < idx._block_size:
                mask = mask.narrow(axis, 0, live)
    return mask


# TODO(joydddd): Add support for stack tensor in ref mode.
@_decorators.ref(load)
def _(
    tensor: torch.Tensor,
    index: list[object],
    extra_mask: torch.Tensor | None = None,
    eviction_policy: str | None = None,
) -> torch.Tensor:
    from ..runtime.ref_mode import broadcast_singleton_tile_load
    from ..runtime.ref_mode import device_load
    from ..runtime.ref_mode import enclosed_slice_indices
    from ..runtime.ref_mode import positional_index
    from ..runtime.ref_mode import record_tile_load
    from ..runtime.ref_mode import slice_indices
    from ..runtime.ref_mode import with_new_axes
    from ..runtime.ref_mode import without_new_axes
    from ..runtime.ref_mode import zero_dim_indices_as_integers
    from ..runtime.ref_mode import zero_dim_indices_under_a_mask
    from .ref_tile import RefTile

    original_index = index
    index = list(index)
    # A 0-d index tensor beside tiles, slices and integers is the integer it
    # holds, ahead of the layout of the index tensors: it takes no dim.
    masked_out = False
    if extra_mask is None:
        index = zero_dim_indices_as_integers(tensor, index)
    else:
        # Under a mask a 0-d index outside its dim is an element out of range,
        # which the masked load reads as masked: CuTe's code is held to that
        # where a masked load reads a tensor the body has filled, through a
        # 0-d tensor the body makes (``test_atomic_ops.py``,
        # ``test_negative_tensor_scalar_and_mask_semantics_match_load_reference``).
        index, masked_out = zero_dim_indices_under_a_mask(tensor, index)
    # What follows matches an entry with the dim at its position: a None
    # leaves the index and the mask, and the result gets its dim back.
    index, new_axes, rank = positional_index(tensor, index)

    tensor, index = broadcast_singleton_tile_load(tensor, index)

    if extra_mask is None:
        # Tiles, and slices that lie between index tensors, become index tensors
        indices = enclosed_slice_indices(
            tensor, [idx.index if isinstance(idx, RefTile) else idx for idx in index]
        )
        # Several index tensors broadcast or form a Cartesian product
        indices = _ref_layout_indices(tensor, index, indices)
        # Integer and slice indices give a view.
        value = device_load(
            # pyrefly: ignore [bad-argument-type, bad-index]
            with_new_axes(tensor[tuple(indices)], new_axes)
        )
        return record_tile_load(value, original_index)

    if (
        new_axes
        and tensor.ndim == 1
        and len(index) == 1
        and isinstance(index[0], slice)
        and index[0] == slice(None)
        and isinstance(extra_mask, torch.Tensor)
        and coordinate_view_mask(original_index, extra_mask.shape)
    ):
        # A full slice needs no gather or bounds check. Keep independent
        # mask axes in place, including a column mask on a column vector.
        while extra_mask.ndim > rank and extra_mask.size(0) == 1:
            extra_mask = extra_mask.squeeze(0)
        view = with_new_axes(tensor, new_axes)
        return record_tile_load(torch.where(extra_mask, view, 0), original_index)

    extra_mask = without_new_axes(extra_mask, new_axes, rank)
    # A mask with dims of one element ahead of the loaded elements' is taken
    # without them, as the store takes its mask and as compiled code takes
    # this one: the loaded value has the elements' dims.
    region_rank = rank - len(new_axes)
    while extra_mask.dim() > region_rank and extra_mask.size(0) == 1:
        extra_mask = extra_mask.squeeze(0)
    broadcast = _ref_broadcast_indices(tensor, index)
    extra_mask = _ref_live_load_mask(extra_mask, tensor, index, broadcast)
    if masked_out:
        extra_mask = torch.zeros_like(extra_mask)
    # Create zero result matching mask shape
    result = torch.zeros(extra_mask.shape, dtype=tensor.dtype, device=tensor.device)

    if broadcast is not None:
        # Clamp each index tensor; an element it had to clamp reads as masked.
        source, broadcast, integer_out = _ref_gather_source(tensor, broadcast)
        valid_mask = (
            torch.zeros_like(extra_mask, dtype=torch.bool)
            if integer_out
            else extra_mask
        )
        for dim, idx in enumerate(broadcast):
            if isinstance(idx, torch.Tensor):
                valid_mask = valid_mask & (idx >= 0) & (idx < tensor.shape[dim])
                broadcast[dim] = idx.clamp(0, source.shape[dim] - 1)
        return with_new_axes(
            # pyrefly: ignore [bad-index]
            torch.where(valid_mask, source[tuple(broadcast)], result),
            new_axes,
        )

    index = slice_indices(
        tensor, [idx.index if isinstance(idx, RefTile) else idx for idx in index]
    )
    # Process indices: clamp tensor indices
    source, index, integer_out = _ref_gather_source(tensor, index)
    orig_indices, safe_indices, is_tensor_mask = [], [], []
    for i, idx in enumerate(index):
        if isinstance(idx, torch.Tensor):
            dim_size = source.shape[i] if i < len(source.shape) else source.numel()
            orig_indices.append(idx)
            safe_indices.append(torch.clamp(idx, 0, dim_size - 1))
            is_tensor_mask.append(True)
        else:
            orig_indices.append(idx)
            safe_indices.append(idx)
            is_tensor_mask.append(False)

    # Apply broadcasting if we have multiple tensor indices
    tensor_positions = [i for i, is_tensor in enumerate(is_tensor_mask) if is_tensor]

    if len(tensor_positions) > 1:
        # Add unsqueeze operations for broadcasting
        broadcast_indices = []
        for i, (idx, is_tensor) in enumerate(
            zip(safe_indices, is_tensor_mask, strict=False)
        ):
            if is_tensor:
                new_idx = idx
                # Add dimension for each other tensor index
                for j, other_pos in enumerate(tensor_positions):
                    if other_pos != i:
                        new_idx = new_idx.unsqueeze(j if other_pos < i else -1)
                broadcast_indices.append(new_idx)
            else:
                broadcast_indices.append(idx)
        values = source[tuple(broadcast_indices)]
    else:
        values = source[tuple(safe_indices)]

    # Build validity mask
    valid_mask = (
        torch.zeros_like(extra_mask, dtype=torch.bool)
        if integer_out
        else extra_mask.clone()
    )
    for i, (orig_idx, is_tensor) in enumerate(
        zip(orig_indices, is_tensor_mask, strict=False)
    ):
        if is_tensor:
            dim_size = tensor.shape[i] if i < len(tensor.shape) else tensor.numel()
            in_bounds = (orig_idx >= 0) & (orig_idx < dim_size)
            # Broadcast to match mask shape by adding dimensions
            # Count how many tensor indices come before and after this one
            n_before = sum(1 for j in range(i) if is_tensor_mask[j])
            n_after = sum(
                1 for j in range(i + 1, len(is_tensor_mask)) if is_tensor_mask[j]
            )

            # Add dimensions: n_after dimensions at the end, n_before at the beginning
            for _ in range(n_after):
                in_bounds = in_bounds.unsqueeze(-1)
            for _ in range(n_before):
                in_bounds = in_bounds.unsqueeze(0)
            valid_mask = valid_mask & in_bounds

    value = with_new_axes(torch.where(valid_mask, values, result), new_axes)
    return record_tile_load(value, original_index)


@has_side_effect
@_decorators.api(tiles_as_sizes=True, allow_host_tensor=True)
def prefetch(
    tensor: torch.Tensor,
    index: list[object],
    extra_mask: torch.Tensor | None = None,
) -> None:
    """Hint that ``tensor[index]`` will be read soon by warming the L2 cache.

    ``index`` and ``extra_mask`` follow :func:`load` (tiles, integers,
    slices, ``hl.arange`` / integer-tensor gathers).  Nothing is returned and
    nothing is ordered: a prefetch neither waits for earlier stores nor makes
    later loads see anything, so dropping it never changes a result.  (One
    exception, on Triton, Gluon and TileIR: an fp16 sum of matmuls is added
    up in fp32 only in kernels of one simple form.  A prefetch can take a
    kernel out of that form, for example with a loop, a branch or a tunable
    of its own, or by reading the sum or a factor: KNOWN_GAPS.md,
    16-bit-sum-of-matmuls-rounded-on-the-way.)  Unlike
    :func:`load` it takes no ``indexing``, eviction-policy or cache-modifier
    config slot, so adding one leaves every load's tunables where they were.
    A bool in ``index``, which :func:`load` refuses, is read as the integer 0
    or 1 here.

    On the Triton and Gluon backends compiling for NVIDIA GPUs (PTX) its form
    is its entry in the ``prefetch_indexing`` config key (one per
    ``hl.prefetch``, in code order; the key exists when some prefetch of the
    kernel can take the ``"tensor_descriptor"`` form).

    In a top-level loop whose only effects are prefetches, later loops' stores
    need not wait for its loads, so the values that compute a prefetch's index
    or guard may come from such a store, and from different stores for
    different loads (or elements): keep every value those loads can see a
    valid index, or take the index and its guard from one element of one load.

    On NVIDIA GPUs (Triton and Gluon backends), in the ``"pointer"`` form
    (the default), when the last index is a full slice or a tile of a
    stride-1 dim and there is no ``extra_mask``, each element of the leading
    indices issues one ``cp.async.bulk.prefetch.L2`` covering its row segment
    (sm_90+).  Any other prefetch issues ``prefetch.global.L2`` per element
    (one 128-byte line each).

    In the ``"tensor_descriptor"`` form (sm_90+), it is
    ``cp.async.bulk.prefetch.tensor`` of the TMA box the subscript describes,
    issued by one lane of one warp from a tensor map the host builds: extent 1
    at a scalar index, the block size at a tile (a reduction's chunk at a
    rolled full slice), the full extent at the other full slices; a box dim
    longer than 256 elements, or a box over 96 KB, is covered by consecutive
    boxes (at most 16).  It needs what a bulk prefetch needs (above), static
    sizes and strides a TMA descriptor accepts, box rows of a multiple of 16
    bytes, index kinds a box describes (scalars, tiles, full slices), a
    tensor that is a kernel input or a view starting a multiple of 16 bytes
    past one (not a tensor host code allocates), and PyTorch's native CUDA
    caching allocator (not cudaMallocAsync); otherwise the prefetch keeps the
    pointer form, as it does for a call whose tensor has no 16-byte aligned
    base.  Each distinct tensor (address, shape, strides) and box gets its
    own 128-byte map, encoded on the launch path; past a per-device cap on
    the maps no CUDA graph captured, an eager call drops them.  The form
    suits tensors whose address stays fixed across calls, such as weights.
    The autotuner searches ``prefetch_indexing``, and its benchmarks reuse
    one set of inputs, so they do not see the map a tensor whose address
    changes every call (an activation) builds each call: give such a
    prefetch "pointer" in a fixed config.

    Other targets drop it.

    Args:
        tensor: The tensor to prefetch from
        index: The indices to use to index into the tensor
        extra_mask: The extra mask (beyond automatic tile bounds masking) to apply to the tensor
    Returns:
        None
    """
    raise exc.NotInsideKernel


@_decorators.prepare_args(prefetch)
def _(
    tensor: torch.Tensor,
    index: list[object],
    extra_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[object], torch.Tensor | None]:
    from .tile_proxy import Tile

    if not isinstance(tensor, torch.Tensor):
        raise NotImplementedError(f"Cannot prefetch from type: {type(tensor)}")
    index = Tile._tiles_to_sizes_for_index(index)
    return (tensor, normalize_index_slices(tensor.shape, index), extra_mask)


# The node meta key of a prefetch's ``prefetch_indexing`` slot
# (``device_ir._number_prefetches``).
PREFETCH_SLOT_META = "prefetch_slot"


def prefetch_is_bulk(
    tensor: torch.Tensor, index: Sequence[object], has_extra_mask: bool
) -> bool:
    """Whether ``hl.prefetch(tensor, index)`` issues one bulk L2 prefetch per
    element of its leading indices: the last index is a full slice or a tile
    of a stride-1 dim, there is no extra mask, and the target is sm_90+."""
    env = CompileEnvironment.current()
    capability = env.ptx_capability
    if capability is None or capability < (9, 0) or has_extra_mask:
        return False
    if tensor.ndim == 0 or len(index) != tensor.ndim:
        return False
    if any(idx is None or idx is Ellipsis for idx in index):
        return False
    stride = tensor.stride(-1)
    if not (isinstance(stride, int) and stride == 1):
        return False
    if env.known_equal(tensor.size(-1), 1):
        return False
    last = index[-1]
    if isinstance(last, slice):
        return last.start is None and last.stop is None and last.step is None
    return isinstance(last, torch.SymInt) and env.get_block_id(last) is not None


@_decorators.register_fake(prefetch)
def _(
    tensor: torch.Tensor,
    index: list[object],
    extra_mask: torch.Tensor | None = None,
) -> None:
    # Allocate the reduction dims of full slices as ``hl.load`` does, except
    # a bulk prefetch's row segment, which its byte count covers (the tensor
    # form's box spans it too).
    if prefetch_is_bulk(tensor, index, extra_mask is not None):
        index = [*index[:-1], 0]
    # The index of a hint: a bool in it is not refused.
    SubscriptIndexing.compute_shape(tensor, index, hint=True)
    return None


@_decorators.codegen(prefetch, "common")
def _(state: CodegenState) -> None:
    return None  # a hint: targets without a prefetch drop it


@_decorators.ref(prefetch)
def _(
    tensor: torch.Tensor,
    index: list[object],
    extra_mask: torch.Tensor | None = None,
) -> None:
    return None
