"""Kernels shared by the tests of several index tensors in one subscript
(``test_index_tensor_broadcast.py`` on the CPU, ``test_indexing.py`` on the
GPU).  ``cm = rows[tile_m]`` and ``cn = cols[tile_n]`` are 1-D index tensors
of two tiles: beside each other they index two dims independently, and with
an index tensor of two dims they broadcast as in PyTorch, the dims aligned
at the last one."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import helion
import helion.language as hl

if TYPE_CHECKING:
    from typing import Any

    from helion.runtime.kernel import Kernel


@helion.kernel(static_shapes=True)
def pairs_loaded(
    x2: torch.Tensor,
    x3: torch.Tensor,
    y3: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    idx: torch.Tensor,
    one: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """``x2`` of n x n, ``x3`` of 2 x n x n, ``y3`` of n x 4 x n, ``one`` of
    one element; the values of :func:`pairs_loaded_reference`."""
    vector_column = torch.empty_like(x2)
    column_row = torch.empty_like(x2)
    row_column = torch.empty_like(x2)
    int_ahead = torch.empty_like(x2)
    scalar_ahead = torch.empty_like(x2)
    slice_between = torch.empty_like(x2)
    unit_behind_tile = torch.empty_like(x2)
    scalar_behind_tile = torch.empty_like(x2)
    for tile_m, tile_n in hl.tile(x2.shape):
        cm = rows[tile_m]
        cn = cols[tile_n]
        row = idx[0]
        # One dim beside two: ``cm`` runs along the last dim of the value.
        vector_column[tile_n, tile_m] = x2[cm, cn[:, None]]
        # Two dims each, in the order of the value's dims and against it.
        column_row[tile_m, tile_n] = x2[cm[:, None], cn[None, :]]
        row_column[tile_m, tile_n] = x2[cn[None, :], cm[:, None]]
        # An int and a 0-d index tensor ahead of the pair.
        int_ahead[tile_n, tile_m] = x3[1, cm, cn[:, None]]
        scalar_ahead[tile_n, tile_m] = x3[row, cm, cn[:, None]]
        # A slice between the two: they do not broadcast together.
        slice_between[tile_m, tile_n] = y3[cm, :, cn].sum(1)
        # A tile ahead of a broadcast whose first index tensor has fewer
        # dims than the broadcast: one dim of one element, and none.
        unit_behind_tile[tile_m, tile_n] = y3[tile_m, one[:], cn[:, None]].squeeze(2)
        scalar_behind_tile[tile_m, tile_n] = y3[tile_m, row, cn]
    return (
        vector_column,
        column_row,
        row_column,
        int_ahead,
        scalar_ahead,
        slice_between,
        unit_behind_tile,
        scalar_behind_tile,
    )


def pairs_loaded_reference(
    x2: torch.Tensor,
    x3: torch.Tensor,
    y3: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    idx: torch.Tensor,
    one: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    return (
        x2[rows[None, :], cols[:, None]],
        x2[rows[:, None], cols[None, :]],
        x2[cols[None, :], rows[:, None]],
        x3[1][rows[None, :], cols[:, None]],
        x3[idx[0]][rows[None, :], cols[:, None]],
        y3[rows][:, :, cols].sum(1),
        y3[:, one[0]][:, cols],
        y3[:, idx[0]][:, cols],
    )


@helion.kernel(static_shapes=True)
def ranks_loaded(
    y3: torch.Tensor,
    z4: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    four: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``z4`` of n x 4 x 4 x n and ``four``, a permutation of 4; the values
    of :func:`ranks_loaded_reference`.  Index tensors of three and of two
    dims in one broadcast: each is laid out by its own dims at the end of
    the broadcast's, when the broadcast is the whole value and when it
    stands behind a tile."""
    whole = torch.empty([y3.size(0), y3.size(2)], dtype=y3.dtype, device=y3.device)
    behind_tile = torch.empty_like(whole)
    for tile_m, tile_n in hl.tile(whole.shape):
        cm = rows[tile_m]
        cn = cols[tile_n]
        sel = four[:]
        loaded = y3[cm[:, None, None], sel[:, None], cn[None, :]]
        whole[tile_m, tile_n] = loaded.sum(1)
        loaded = z4[tile_m, sel[:, None, None], sel[:, None], cn[None, :]]
        behind_tile[tile_m, tile_n] = loaded.sum(1).sum(1)
    return whole, behind_tile


def ranks_loaded_reference(
    y3: torch.Tensor,
    z4: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    four: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        y3[rows][:, four][:, :, cols].sum(1),
        z4[:, four][:, :, four][:, :, :, cols].sum(1).sum(1),
    )


@helion.kernel(static_shapes=True)
def diagonals_loaded(x2: torch.Tensor, cols: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Both outputs hold ``x2[cols, cols]``: a 1-D index tensor beside its
    own row, and one index tensor of two dims used twice."""
    vector_row = torch.empty([x2.size(0)], dtype=x2.dtype, device=x2.device)
    column_twice = torch.empty([x2.size(0)], dtype=x2.dtype, device=x2.device)
    for tile in hl.tile(x2.size(0)):
        c = cols[tile]
        vector_row[tile] = x2[c, c[None, :]].sum(0)
        column = c[:, None]
        column_twice[tile] = x2[column, column].sum(1)
    return vector_row, column_twice


@helion.kernel(static_shapes=True)
def column_twice_behind_tile(y3: torch.Tensor, four: torch.Tensor) -> torch.Tensor:
    """``y3[:, four, four].sum(1)``: one index tensor of two dims used twice
    behind a tile, so that the broadcast is not the whole value and its
    index expressions are expanded."""
    out = torch.empty([y3.size(0)], dtype=y3.dtype, device=y3.device)
    for tile in hl.tile(y3.size(0)):
        column = four[:][:, None]
        out[tile] = y3[tile, column, column].sum(1).sum(1)
    return out


@helion.kernel(static_shapes=True)
def scalar_twice(
    cube: torch.Tensor, idx: torch.Tensor, cols: torch.Tensor
) -> torch.Tensor:
    """``cube`` of 8 x 8 x n: ``cube[idx, idx][:, cols]``, a 0-d index tensor
    used twice ahead of a 1-D one."""
    out = torch.empty(
        [cube.size(0), cube.size(2)], dtype=cube.dtype, device=cube.device
    )
    for tile_m, tile_n in hl.tile(out.shape, block_size=[1, None]):
        row = idx[tile_m.begin]
        c = cols[tile_n]
        out[tile_m, tile_n] = cube[row, row, c][None, :]
    return out


@helion.kernel(static_shapes=True)
def pairs_stored(
    x2: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """The values of :func:`pairs_stored_reference`: ``x2`` stored through
    the index pairs of :func:`pairs_loaded`, the last by ``hl.atomic_add``
    into zeros."""
    vector_column = torch.zeros_like(x2)
    column_row = torch.zeros_like(x2)
    row_column = torch.zeros_like(x2)
    added = torch.zeros_like(x2)
    for tile_m, tile_n in hl.tile(x2.shape):
        cm = rows[tile_m]
        cn = cols[tile_n]
        vector_column[cm, cn[:, None]] = x2[tile_n, tile_m]
        column_row[cm[:, None], cn[None, :]] = x2[tile_m, tile_n]
        row_column[cn[None, :], cm[:, None]] = x2[tile_m, tile_n]
        hl.atomic_add(added, [cm, cn[:, None]], x2[tile_n, tile_m])
    return vector_column, column_row, row_column, added


@helion.kernel(static_shapes=True)
def diagonal_stored(x2: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """Zeros with column 0 of ``x2`` on the diagonal, at ``cols``: a store
    through one index tensor of two dims used twice."""
    out = torch.zeros_like(x2)
    for tile in hl.tile(x2.size(0)):
        column = cols[tile][:, None]
        out[column, column] = x2[tile, 0][:, None]
    return out


def diagonal_stored_reference(x2: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x2)
    out[cols, cols] = x2[:, 0]
    return out


def pairs_stored_reference(
    x2: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    vector_column = torch.zeros_like(x2)
    vector_column[rows[None, :], cols[:, None]] = x2
    column_row = torch.zeros_like(x2)
    column_row[rows[:, None], cols[None, :]] = x2
    row_column = torch.zeros_like(x2)
    row_column[cols[None, :], rows[:, None]] = x2
    return vector_column, column_row, row_column, vector_column


# The arguments of ``pairs_loaded`` and its reference, as ``inputs`` names them.
PAIRS_LOADED_ARGUMENTS = ("x2", "x3", "y3", "rows", "cols", "idx", "one")
# Those of ``ranks_loaded`` and its reference.
RANKS_LOADED_ARGUMENTS = ("y3", "z4", "rows", "cols", "four")


def inputs(device: torch.device | str, n: int) -> dict[str, torch.Tensor]:
    """The arguments of the kernels by name, on ``device``, for indexed dims
    of ``n`` elements; ``rows`` and ``cols`` are permutations."""
    generator = torch.Generator().manual_seed(0)

    def small(*shape: int) -> torch.Tensor:
        # Small integers: every sum of them is exact in float32.
        return torch.randint(-4, 5, shape, generator=generator).float().to(device)

    return {
        "x2": small(n, n),
        "x3": small(2, n, n),
        "y3": small(n, 4, n),
        "cube": small(8, 8, n),
        "rows": torch.randperm(n, generator=generator).to(device),
        "cols": torch.randperm(n, generator=generator).to(device),
        "idx": torch.randint(0, 2, (8,), generator=generator).to(device),
        "one": torch.tensor([3]).to(device),
        "four": torch.randperm(4, generator=generator).to(device),
        "z4": small(n, 4, 4, n),
    }


def cases(
    device: torch.device | str, n: int
) -> list[tuple[Kernel[Any], tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], int]]:
    """Each kernel with its arguments (of :func:`inputs`), the eager values
    of its outputs and the number of its tunable tiles."""
    t = inputs(device, n)
    loads = tuple(t[name] for name in PAIRS_LOADED_ARGUMENTS)
    ranks = tuple(t[name] for name in RANKS_LOADED_ARGUMENTS)
    stores = (t["x2"], t["rows"], t["cols"])
    diagonal = t["x2"][t["cols"], t["cols"]]
    twice = t["cube"][t["idx"], t["idx"]][:, t["cols"]]
    return [
        (pairs_loaded, loads, pairs_loaded_reference(*loads), 2),
        (ranks_loaded, ranks, ranks_loaded_reference(*ranks), 2),
        (diagonals_loaded, (t["x2"], t["cols"]), (diagonal, diagonal), 1),
        (
            column_twice_behind_tile,
            (t["y3"], t["four"]),
            (t["y3"][:, t["four"], t["four"]].sum(1),),
            1,
        ),
        # ``scalar_twice`` fixes its row block at 1: one tunable tile.
        (scalar_twice, (t["cube"], t["idx"], t["cols"]), (twice,), 1),
        (pairs_stored, stores, pairs_stored_reference(*stores), 2),
        (
            diagonal_stored,
            (t["x2"], t["cols"]),
            (diagonal_stored_reference(t["x2"], t["cols"]),),
            1,
        ),
    ]
