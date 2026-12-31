"""Kernels shared by the tests of a reduction that keeps a full-slice dim
(``test_cute_kept_row_reductions.py`` and ``test_cute_hoist_warp_reduce.py``):
``out[tile, :] = y[tile, :, :].sum(-1)`` reduces the last dim and keeps the
row, so every element of the row is an output element.  With the row on
fewer threads than it has elements and a vector width above 1, a thread
walks its elements of the row in a constexpr V-loop that encloses the
reduction over the other dim; ``hoist_warp_reduce`` must leave that loop
alone, as it leaves a tile's."""

from __future__ import annotations

from typing import TYPE_CHECKING

import helion
import helion.language as hl

if TYPE_CHECKING:
    import torch

# Layouts of the kept-row kernels on ``y`` of [3, 32, 4].  ``num_threads``
# lists the tile, the kept row and the reduced dim; ``cute_vector_widths`` and
# ``cute_lane_layouts`` list the kept row first, then the reduced dim, then
# the tile.  The persistent strategy of the row walks one packet of two or
# four lanes per thread, or several packets of them:
KEPT_ROW_PACKETS: dict[str, dict[str, object]] = {
    "two_lanes": {
        "block_sizes": [1],
        "num_threads": [0, 16, 0],
        "cute_vector_widths": [2, 2, 2],
    },
    "two_packets": {
        "block_sizes": [1],
        "num_threads": [0, 8, 0],
        "cute_vector_widths": [2, 2, 2],
    },
    "four_lanes": {
        "block_sizes": [1],
        "num_threads": [0, 8, 0],
        "cute_vector_widths": [4, 4, 4],
    },
    "strided": {
        "block_sizes": [1],
        "num_threads": [0, 16, 0],
        "cute_vector_widths": [2, 2, 2],
        "cute_lane_layouts": ["strided", "strided", "strided"],
    },
}
# Two threads on the row with four packets of four lanes each, and the row
# walked by a looped reduction strategy (``reduction_loops``), whose V-loop is
# ``reduction_vec_lane_N``: one chunk of 32 elements, and chunks of 8 beside
# tiles of two rows.
KEPT_ROW_CHUNKS: dict[str, dict[str, object]] = {
    "four_packets": {
        "block_sizes": [1],
        "num_threads": [1, 2, 0],
        "cute_vector_widths": [4, 4, 16],
    },
    "looped": {
        "block_sizes": [1],
        "num_threads": [0, 2, 0],
        "reduction_loops": [32],
        "cute_vector_widths": [4, 1, 1],
    },
    "looped_chunks": {
        "block_sizes": [2],
        "num_threads": [1, 1, 4],
        "reduction_loops": [8],
        "cute_vector_widths": [8, 16, 4],
    },
}


@helion.kernel(backend="cute", static_shapes=True)
def kept_row_sums(y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[r, c] = y[r, c, :].sum()``."""
    for tile in hl.tile(y.size(0)):
        out[tile, :] = y[tile, :, :].sum(-1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def kept_row_maxima(y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[r, c] = y[r, c, :].amax()``."""
    for tile in hl.tile(y.size(0)):
        out[tile, :] = y[tile, :, :].amax(-1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def kept_row_means(y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[r, c] = y[r, c, :].mean()``."""
    for tile in hl.tile(y.size(0)):
        out[tile, :] = y[tile, :, :].mean(-1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def kept_row_sums_less_maxima(y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[r, c] = y[r, c, :].sum() - y[r, c, :].amax()``: two reductions
    over the last dim in the kept row's lane loop."""
    for tile in hl.tile(y.size(0)):
        out[tile, :] = y[tile, :, :].sum(-1) - y[tile, :, :].amax(-1)
    return out


# ``kept_row_maxima_summed`` on ``y`` of [3, 32, 4]: the row that the first
# reduction keeps and the second reduces, walked by the looped strategy on
# two threads in packets of two lanes.
SUMMED_ROW_LOOPED: dict[str, object] = {
    "block_sizes": [1],
    "num_threads": [1, 2, 0],
    "reduction_loops": [32],
    "cute_vector_widths": [2, 4, 8],
}


@helion.kernel(backend="cute", static_shapes=True)
def kept_row_maxima_summed(y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[r] = y[r, :, :].amax(-1).sum(-1)``: the first reduction keeps the
    row and the second reduces it.  (Two sums would be one over both axes.)"""
    for tile in hl.tile(y.size(0)):
        out[tile] = y[tile, :, :].amax(-1).sum(-1)
    return out


# ``rows_times_a_matrix`` on ``x`` of [3, 16] and ``y`` of [16, 32]: a thread to
# each element of the contracted dim, and the columns on four in packets of four
# lanes.  ``num_threads`` lists the tile, the contracted dim and the columns.
PRODUCT_PACKETS: dict[str, object] = {
    "block_sizes": [1],
    "num_threads": [0, 16, 4],
    "cute_vector_widths": [4, 4, 4],
}


@helion.kernel(backend="cute", static_shapes=True)
def rows_times_a_matrix(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, copy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``out[r, c] = (x[r, :] * y[:, c]).sum()`` as a matrix product, and the
    row once more."""
    for tile in hl.tile(x.size(0)):
        row = x[tile, :]
        copy[tile, :] = row + 1
        out[tile, :] = row @ y[:, :]
    return out, copy


# ``row_sums_then_kept_row_sums`` on ``x`` of [8, 256] and ``y`` of [3, 32, 4]:
# the first root's column tile on 32 threads in packets of four lanes, the
# lanes of the reduction it feeds.  ``block_sizes`` and ``num_threads`` list
# the row tile, the column tile and the second root's tile (then ``y``'s row
# and last dim); ``cute_vector_widths`` lists ``y``'s row and last dim first.
ANOTHER_ROOTS_PACKETS: dict[str, object] = {
    "block_sizes": [1, 128, 1],
    "num_threads": [1, 32, 0, 0, 0],
    "cute_vector_widths": [1, 1, 1, 4, 1],
}


@helion.kernel(backend="cute", static_shapes=True)
def row_sums_then_kept_row_sums(
    x: torch.Tensor, y: torch.Tensor, sums: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Two root loops: ``sums[r] = x[r, :].sum()`` over a column tile, whose
    vector lanes are that reduction's own, then ``kept_row_sums`` of ``y``,
    whose reduction the first root's lane loop does not enclose."""
    m, n = x.size()
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=x.dtype)
        for tile_n in hl.tile(n):
            acc = acc + x[tile_m, tile_n].sum(-1)
        sums[tile_m] = acc
    for tile in hl.tile(y.size(0)):
        out[tile, :] = y[tile, :, :].sum(-1)
    return out
