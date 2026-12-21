"""Kernels shared by the tests of the thread layout under an ``hl.split``
view (``test_cute_split_view_layouts.py`` on the CPU,
``test_cute_split_view_consumers.py`` on the GPU).  Each splits the rows of
``x`` (n x 16) and puts ``b``, a view whose dim rides the lane of the block
of ``x``'s columns, beside the lane of another block: the ``:`` of the four
planes it is stored to, the ``:`` of ``narrow`` (n x 4) it is added to, or
a view of ``narrow``'s row.  The halves' coordinate is the lane itself
(``lane % 8``), the pairs' is ``lane // 2`` and the quads' ``lane // 4``."""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def planes_of_halves(x: torch.Tensor) -> torch.Tensor:
    """Four planes, each the second half of every row of ``x``."""
    n = x.size(0)
    planes = x.new_zeros([4, n, 8])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, 8])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        planes[:, tile, :] = b[None, :, :]
    return planes


@helion.kernel(static_shapes=True)
def planes_of_pairs(x: torch.Tensor) -> torch.Tensor:
    """Four planes, each the second element of every pair of ``x``'s rows."""
    n = x.size(0)
    planes = x.new_zeros([4, n, 8])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 8, 2])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows)
        planes[:, tile, :] = b[None, :, :]
    return planes


@helion.kernel(static_shapes=True)
def planes_of_quads(x: torch.Tensor) -> torch.Tensor:
    """Six planes, each the last element of every four of ``x``'s rows: a
    pair split of a pair split, whose coordinate is ``lane // 4``.  (The
    default config refuses the second split, an ``hl.split`` of a value
    that is no load; the tests take configs at which it compiles.)"""
    n = x.size(0)
    planes = x.new_zeros([6, n, 4])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 8, 2])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows)
        _, c = hl.split(b.reshape([tile, 4, 2]))  # pyrefly: ignore[no-matching-overload]
        planes[:, tile, :] = c[None, :, :]
    return planes


@helion.kernel(static_shapes=True)
def halves_beside_a_row(x: torch.Tensor, narrow: torch.Tensor) -> torch.Tensor:
    """Every sum of an element of a row's second half and one of ``narrow``'s
    row: the view's dim beside the dim of another block in one value."""
    n = x.size(0)
    out = x.new_zeros([n, 8, 4])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, 8])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        out[tile, :, :] = b[:, :, None] + narrow[tile, :][:, None, :]
    return out


@helion.kernel(static_shapes=True)
def halves_beside_halves(x: torch.Tensor, narrow: torch.Tensor) -> torch.Tensor:
    """Every sum of an element of the second half of ``x``'s row and one of
    the second half of ``narrow``'s: two views, of two source blocks, in one
    value."""
    n = x.size(0)
    out = x.new_zeros([n, 8, 2])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, 8])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        others = narrow[tile, :].reshape([tile, 2, 2])  # pyrefly: ignore[no-matching-overload]
        _, c = hl.split(others.permute(0, 2, 1))
        out[tile, :, :] = b[:, :, None] + c[:, None, :]
    return out


@helion.kernel(static_shapes=True)
def pairs_beside_halves(x: torch.Tensor, narrow: torch.Tensor) -> torch.Tensor:
    """:func:`halves_beside_halves` with the second element of every pair
    of ``x``'s row for its second half."""
    n = x.size(0)
    out = x.new_zeros([n, 8, 2])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 8, 2])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows)
        others = narrow[tile, :].reshape([tile, 2, 2])  # pyrefly: ignore[no-matching-overload]
        _, c = hl.split(others.permute(0, 2, 1))
        out[tile, :, :] = b[:, :, None] + c[:, None, :]
    return out


@helion.kernel(static_shapes=True)
def pairs_and_halves_of_one_row(x: torch.Tensor) -> torch.Tensor:
    """Every sum of the second element of a pair of ``x``'s row and an
    element of its second half: two views of one source block, whose lane
    holds one pair of the two coordinates (``lane // 2``, ``lane % 8``)."""
    n = x.size(0)
    out = x.new_zeros([n, 8, 8])
    for tile in hl.tile(n):
        row = x[tile, :]
        pairs = row.reshape([tile, 8, 2])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(pairs)
        rows = row.reshape([tile, 2, 8])  # pyrefly: ignore[no-matching-overload]
        _, c = hl.split(rows.permute(0, 2, 1))
        out[tile, :, :] = b[:, :, None] + c[:, None, :]
    return out


@helion.kernel(static_shapes=True)
def halves_across_their_row(x: torch.Tensor) -> torch.Tensor:
    """The second half of every row, repeated along a ``:`` of 16: the
    store's own ``:`` has the block of ``x``'s columns, the view's source,
    whose lane holds one pair of the column and the view's coordinate."""
    n = x.size(0)
    out = x.new_zeros([n, 16, 8])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, 8])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        out[tile, :, :] = b[:, None, :]
    return out


@helion.kernel(static_shapes=True)
def halves_beside_a_row_summed(x: torch.Tensor, narrow: torch.Tensor) -> torch.Tensor:
    """The value of :func:`halves_beside_a_row` summed over ``narrow``'s dim
    before any store."""
    n = x.size(0)
    out = x.new_zeros([n, 8])
    for tile in hl.tile(n):
        rows = x[tile, :].reshape([tile, 2, 8])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        out[tile, :] = (b[:, :, None] + narrow[tile, :][:, None, :]).sum(-1)
    return out


@helion.kernel(static_shapes=True)
def planes_of_scaled_halves(x: torch.Tensor) -> torch.Tensor:
    """Four planes of the second half of every row times the row's sum: the
    block of ``x``'s columns is also reduced, and owns a thread axis at the
    default config."""
    n = x.size(0)
    planes = x.new_zeros([4, n, 8])
    for tile in hl.tile(n):
        row = x[tile, :]
        rows = row.reshape([tile, 2, 8])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        planes[:, tile, :] = b[None, :, :] * row.sum(-1)[None, :, None]
    return planes


@helion.kernel(static_shapes=True)
def scaled_halves(x: torch.Tensor) -> torch.Tensor:
    """:func:`planes_of_scaled_halves` without the planes: the view's ``:``
    is the store's only free axis."""
    n = x.size(0)
    out = x.new_zeros([n, 8])
    for tile in hl.tile(n):
        row = x[tile, :]
        rows = row.reshape([tile, 2, 8])  # pyrefly: ignore[no-matching-overload]
        _, b = hl.split(rows.permute(0, 2, 1))
        out[tile, :] = b * row.sum(-1)[:, None]
    return out


def inputs(device: torch.device | str, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` of ``n`` x 16 and ``narrow`` of ``n`` x 4 on ``device``."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(n, 16, generator=generator)
    return x.to(device), torch.randn(n, 4, generator=generator).to(device)


def halves(x: torch.Tensor) -> torch.Tensor:
    """The second half of every row: what the kernels call ``b``."""
    return x[:, 8:]
