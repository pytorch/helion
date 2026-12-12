"""Kernels that store an ``hl.split`` view through a ``:``, shared by
``test_cute_split_view_stores.py`` (on the CPU) and
``test_cute_split_view_consumers.py`` (on the GPU).  Each stores ``b``, the
second half of the rows of ``x`` (n x d), whose dim of ``d // 2`` elements is
the split view's; the ``pairs`` kernels split the rows into pairs instead
and store their second elements.  Most have a tensor index in the store's
subscript; ``pair_column_widened`` broadcasts a view dim of one element and
``over_leading_dims`` stores a value of fewer dims than the subscript."""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def pair_column_widened(
    x: torch.Tensor, wide: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """``x`` of n x 2 split into pairs: ``b``, its second column as
    [tile, 1], is a view dim of one element, which has a coordinate.  Each
    output broadcasts it over the 8 columns of ``wide`` another way; the
    values of :func:`pair_column_widened_reference`."""
    n = x.size(0)
    expanded = x.new_zeros([n, 8])
    added = x.new_zeros([n, 8])
    scaled = x.new_zeros([n, 8])
    chosen = x.new_zeros([n, 8])
    signed = x.new_zeros([n, 8])
    by_vector = x.new_zeros([n, 8])
    masked = x.new_zeros([n, 8])
    stored = x.new_zeros([n, 8])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 1, 2])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows)
        row = wide[tile, :]
        # The store itself broadcasts it, then ``expand``, then an op.
        stored[tile, :] = b
        expanded[tile, :] = b.expand(b.size(0), 8)
        added[tile, :] = b + row
        scaled[tile, :] = row * b
        chosen[tile, :] = torch.where(row > 0, b, row)
        signed[tile, :] = torch.where(b > 0, row, -row)
        by_vector[tile, :] = b * w[None, :]
        hl.store(masked, [tile, slice(None)], b + row, extra_mask=row > 0)
    return stored, expanded, added, scaled, chosen, signed, by_vector, masked


def pair_column_widened_reference(
    x: torch.Tensor, wide: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    b = x[:, 1:]
    return (
        b.expand(x.size(0), 8),
        b.expand(x.size(0), 8),
        b + wide,
        wide * b,
        torch.where(wide > 0, b, wide),
        torch.where(b > 0, wide, -wide),
        b * w[None, :],
        torch.where(wide > 0, b + wide, torch.zeros_like(wide)),
    )


@helion.kernel(static_shapes=True)
def over_leading_dims(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``x[:, h:]`` in each of four planes, and under a new axis:
    ``hl.store`` takes a value of fewer dims than its subscript and
    broadcasts it over the leading ones."""
    n, d = x.shape
    h = d // 2
    planes = x.new_zeros([4, n, h])
    plain = x.new_zeros([n, h])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, h])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        hl.store(planes, [slice(None), tile, slice(None)], b)
        hl.store(plain, [None, tile, slice(None)], b)
    return planes, plain


@helion.kernel(static_shapes=True)
def through_tile_index(x: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """``out[cols] = x[:, h:]``."""
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, h])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        out[cols[tile], :] = b
    return out


@helion.kernel(static_shapes=True)
def pairs_through_tile_index(x: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """``out[cols] = x[:, 1::2]``.  The view's dim counts the pairs of a row:
    with ``d == 2`` it has one element and still a coordinate, where the
    halves of a row of two (``through_tile_index``) carry none."""
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, h, 2])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows)
        out[cols[tile], :] = b
    return out


@helion.kernel(static_shapes=True)
def pairs_expanded_through_tile_index(
    x: torch.Tensor, cols: torch.Tensor
) -> torch.Tensor:
    """``out[cols] = x[:, 1:].expand(n, 8)`` for ``x`` of n x 2: ``expand``
    broadcasts the view's dim of one element, and its result has no view
    dim."""
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, 8])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, h, 2])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows)
        out[cols[tile], :] = b.expand(b.size(0), 8)
    return out


@helion.kernel(static_shapes=True)
def behind_int_through_tile_index(x: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """``out[3, cols] = x[:, h:]``."""
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([4, n, h])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, h])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        out[3, cols[tile], :] = b
    return out


@helion.kernel(static_shapes=True)
def through_two_columns(x: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """``out[cols, cols] = x[:, h:]``, through two index tensors of two dims."""
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, n, h])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, h])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        column = cols[tile][:, None]
        column2 = cols[tile][:, None]
        out[column, column2, :] = b[:, None, :]
    return out


@helion.kernel(static_shapes=True)
def behind_zero_dim_index(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``out[idx[0]] = x[:, h:]``: the index tensor has no dims."""
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([4, n, h])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, h])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        row = idx[0]
        out[row, tile, :] = b
    return out


@helion.kernel(static_shapes=True)
def behind_int(x: torch.Tensor) -> torch.Tensor:
    """``out[3] = x[:, h:]``: no tensor index."""
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([4, n, h])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, h])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        out[3, tile, :] = b
    return out


@helion.kernel(static_shapes=True)
def into_stack_tensor(
    x: torch.Tensor, ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    """``x[:, h:]`` into a stack tensor of one pointer, which names
    ``example`` (n x h)."""
    n, d = x.shape
    h = d // 2
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, h])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        stacked = hl.stacktensor_like(example, ptrs[0])
        stacked[tile, :] = b  # pyrefly: ignore[unsupported-operation]
    return example


@helion.kernel(static_shapes=True)
def plain_into_stack_tensor(
    x: torch.Tensor, ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    """The same store of a value that is no split view."""
    n, d = x.shape
    h = d // 2
    for tile in hl.tile(n):
        stacked = hl.stacktensor_like(example, ptrs[0])
        stacked[tile, :] = x[tile, h:] * 1.0  # pyrefly: ignore[unsupported-operation]
    return example


@helion.kernel(static_shapes=True)
def view_under_its_mask(x: torch.Tensor) -> torch.Tensor:
    """``x[:, h:]`` where it is positive: the mask has the coordinate that
    the value re-addresses the ``:`` by."""
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, h])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        hl.store(out, [tile, slice(None)], b, extra_mask=b > 0)
    return out


@helion.kernel(static_shapes=True)
def view_under_pair_mask(x: torch.Tensor, narrow: torch.Tensor) -> torch.Tensor:
    """``x[:, h:]`` in the rows where the second element of ``narrow``'s
    row (n x 2) is positive: the mask's view dim has one element, which
    every thread holds."""
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, h])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        pairs = narrow[tile, :].reshape([tile, 1, 2])  # pyrefly: ignore[no-matching-overload]
        _, v = hl.split(pairs)
        hl.store(out, [tile, slice(None)], b, extra_mask=v > 0)
    return out


@helion.kernel(static_shapes=True)
def filled_under_view_mask(x: torch.Tensor) -> torch.Tensor:
    """``(x[:, h:] > 0).float()`` by a masked store of ones: the stored value
    has one column and no view dim, so the ``:`` keeps each thread's own
    lane, and the mask is a view."""
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, h])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        hl.store(out, [tile, slice(None)], hl.full([tile, 1], 1.0), extra_mask=b > 0)
    return out


@helion.kernel(static_shapes=True)
def pair_under_view_mask(x: torch.Tensor, narrow: torch.Tensor) -> torch.Tensor:
    """The second element of each row of ``narrow`` (n x 2) where
    ``x[:, h:]`` is positive: the stored value's view dim has one element,
    which fills the ``:`` without re-addressing it, and the mask's has
    ``h``."""
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, h])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        pairs = narrow[tile, :].reshape([tile, 1, 2])  # pyrefly: ignore[no-matching-overload]
        _, v = hl.split(pairs)
        hl.store(out, [tile, slice(None)], v, extra_mask=b > 0)
    return out
