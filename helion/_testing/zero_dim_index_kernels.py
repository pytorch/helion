"""Kernels shared by the tests of a 0-d index tensor in a subscript
(``test_zero_dim_index_subscripts.py`` on the CPU, ``test_indexing.py`` on
the GPU): ``row``, a scalar the body loads, takes no dim of the value it
indexes.  Each kernel puts it beside value dims of every kind, and in a
broadcast with index tensors that have dims."""

from __future__ import annotations

import torch

import helion
import helion.language as hl

ROWS = 8


@helion.kernel(static_shapes=True)
def rows_loaded(
    x: torch.Tensor,
    idx: torch.Tensor,
    idx2: torch.Tensor,
    cols: torch.Tensor,
    w: torch.Tensor,
    col: torch.Tensor,
    cube: torch.Tensor,
) -> torch.Tensor:
    """``x`` and ``w`` of 8 x N, ``col`` of 8 x 1, ``cube`` of 8 x 8 x N; the
    value of :func:`loaded_reference`."""
    out = torch.empty_like(x)
    w_t = w.T
    cube_t = cube.permute(0, 2, 1)
    for tile_m, tile_n in hl.tile(x.shape, block_size=[1, None]):
        row = idx[tile_m.begin]
        other = idx2[tile_m.begin]
        c = cols[tile_n]
        # A new axis ahead of the index, behind it and behind the tile.
        acc = x[tile_m, tile_n] + w[None, row, tile_n]
        acc = acc + w[row, None, tile_n]
        acc = acc + w[row, tile_n, None].squeeze(1)[None, :]
        # A tile ahead of the index, two tiles, a second index behind a tile.
        acc = acc + w_t[tile_n, row][None, :]
        acc = acc + cube[row, tile_m, tile_n]
        acc = acc + cube_t[row, tile_n, other][None, :]
        # No value dim at all, behind a mask; a tile on a dim of one element.
        acc = acc + hl.load(w, [row, 3], extra_mask=row % 2 == 0)
        acc = acc + col[row, tile_n]
        # A broadcast with index tensors that have dims: the index ahead of
        # one and behind one, ahead of one of two dims, two ahead of one.
        acc = acc + cube[tile_m, row, c]
        acc = acc + cube_t[tile_m, c, other]
        acc = acc + w[row, c[:, None]].squeeze(1)[None, :]
        acc = acc + cube[row, other, c][None, :]
        out[tile_m, tile_n] = acc
    return out


def loaded_reference(
    x: torch.Tensor,
    idx: torch.Tensor,
    idx2: torch.Tensor,
    cols: torch.Tensor,
    w: torch.Tensor,
    col: torch.Tensor,
    cube: torch.Tensor,
) -> torch.Tensor:
    rows = torch.arange(ROWS, device=x.device)
    expected = x + 3 * w[idx] + w[idx]
    expected = expected + cube[idx, rows] + cube[idx, idx2]
    expected = expected + torch.where(idx % 2 == 0, w[idx, 3], 0.0)[:, None]
    expected = expected + col[idx]
    expected = expected + cube[rows[:, None], idx[:, None], cols[None, :]]
    expected = expected + cube[rows[:, None], idx2[:, None], cols[None, :]]
    return expected + w[idx][:, cols] + cube[idx, idx2][:, cols]


@helion.kernel(static_shapes=True)
def rows_stored(
    x: torch.Tensor, perm: torch.Tensor, cols: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Every output holds ``x * 2`` with its rows at ``perm`` (the planes: at
    plane ``perm % 4`` or at row ``perm`` of each plane, columns at ``cols``),
    as :func:`stored_reference` gives them."""
    first = torch.empty_like(x)
    between = torch.empty_like(x)
    last = torch.empty_like(x)
    behind = torch.empty_like(x)
    behind_t = behind.T
    planes = torch.zeros([4, *x.shape], dtype=x.dtype, device=x.device)
    ahead = torch.zeros([ROWS, *x.shape], dtype=x.dtype, device=x.device)
    after = torch.zeros([ROWS, x.size(1), ROWS], dtype=x.dtype, device=x.device)
    two_dim = torch.zeros_like(x)
    for tile_m, tile_n in hl.tile(x.shape, block_size=[1, None]):
        row = perm[tile_m.begin]
        c = cols[tile_n]
        value = x[tile_m.begin, tile_n] * 2
        first[None, row, tile_n] = value[None, :]
        between[row, None, tile_n] = value[None, :]
        last[row, tile_n, None] = value[:, None]
        behind_t[tile_n, row] = value
        planes[row % 4, tile_m, tile_n] = x[tile_m, tile_n] * 2
        ahead[tile_m, row, c] = x[tile_m, tile_n] * 2
        after[tile_m, c, row] = x[tile_m, tile_n] * 2
        two_dim[row, c[:, None]] = value[:, None]
    return first, between, last, behind, planes, ahead, after, two_dim


def stored_reference(
    x: torch.Tensor, perm: torch.Tensor, cols: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    rows = torch.arange(ROWS, device=x.device)
    permuted = torch.empty_like(x)
    permuted[perm] = x * 2
    planes = torch.zeros([4, *x.shape], dtype=x.dtype, device=x.device)
    planes[perm % 4, rows] = x * 2
    ahead = torch.zeros([ROWS, *x.shape], dtype=x.dtype, device=x.device)
    ahead[rows[:, None], perm[:, None], cols[None, :]] = x * 2
    after = torch.zeros([ROWS, x.size(1), ROWS], dtype=x.dtype, device=x.device)
    after[rows[:, None], cols[None, :], perm[:, None]] = x * 2
    two_dim = torch.zeros_like(x)
    two_dim[perm[:, None], cols[None, :]] = x * 2
    return permuted, permuted, permuted, permuted, planes, ahead, after, two_dim


@helion.kernel(static_shapes=True)
def rows_accumulated(
    x: torch.Tensor, perm: torch.Tensor, cols: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """:func:`rows_stored` with every store an ``hl.atomic_add`` into zeros:
    the same values."""
    first = torch.zeros_like(x)
    between = torch.zeros_like(x)
    last = torch.zeros_like(x)
    behind = torch.zeros_like(x)
    behind_t = behind.T
    planes = torch.zeros([4, *x.shape], dtype=x.dtype, device=x.device)
    ahead = torch.zeros([ROWS, *x.shape], dtype=x.dtype, device=x.device)
    after = torch.zeros([ROWS, x.size(1), ROWS], dtype=x.dtype, device=x.device)
    two_dim = torch.zeros_like(x)
    for tile_m, tile_n in hl.tile(x.shape, block_size=[1, None]):
        row = perm[tile_m.begin]
        c = cols[tile_n]
        value = x[tile_m.begin, tile_n] * 2
        hl.atomic_add(first, [None, row, tile_n], value[None, :])
        hl.atomic_add(between, [row, None, tile_n], value[None, :])
        hl.atomic_add(last, [row, tile_n, None], value[:, None])
        hl.atomic_add(behind_t, [tile_n, row], value)
        hl.atomic_add(planes, [row % 4, tile_m, tile_n], x[tile_m, tile_n] * 2)
        hl.atomic_add(ahead, [tile_m, row, c], x[tile_m, tile_n] * 2)
        hl.atomic_add(after, [tile_m, c, row], x[tile_m, tile_n] * 2)
        hl.atomic_add(two_dim, [row, c[:, None]], value[:, None])
    return first, between, last, behind, planes, ahead, after, two_dim


@helion.kernel(static_shapes=True)
def rows_prefetched(x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """``x * 2``; the prefetches change no value."""
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape, block_size=[1, None]):
        row = ids[tile_m.begin]
        if row >= 0:
            hl.prefetch(x, [None, row, tile_n])
            hl.prefetch(x, [row, None, tile_n])
            hl.prefetch(x, [row, tile_n, None])
        out[tile_m, tile_n] = x[tile_m, tile_n] * 2
    return out


def inputs(device: torch.device | str, columns: int) -> dict[str, torch.Tensor]:
    """The arguments of the kernels by name, on ``device``, for rows of
    ``columns`` elements."""
    generator = torch.Generator().manual_seed(0)

    def small(*shape: int) -> torch.Tensor:
        # Small integers: every sum of them is exact in float32.
        return torch.randint(-4, 5, shape, generator=generator).float().to(device)

    return {
        "x": small(ROWS, columns),
        "w": small(ROWS, columns),
        "col": small(ROWS, 1),
        "cube": small(ROWS, ROWS, columns),
        "idx": torch.randint(0, ROWS, (ROWS,), generator=generator).to(device),
        "idx2": torch.randint(0, ROWS, (ROWS,), generator=generator).to(device),
        "perm": torch.randperm(ROWS, generator=generator).to(device),
        "cols": torch.randperm(columns, generator=generator).to(device),
        "s": torch.tensor(3).to(device),
    }
