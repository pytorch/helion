"""Signed cluster-index bounds for device grouped panel rastering."""

from __future__ import annotations

# Capability marker (see the note in ``block_scaled_row_prefix``): a config
# names the panel of column tiles that the M,N tiles of a device worklist walk
# (``tcgen05_l2_swizzle_size``) wherever its tiles are independent: behind
# the launch guard (a caller's output, placed rows), with an output of its
# own on transposed weights, and with a program in the epilogue whose every
# store goes to storage of the kernel's own, as well as on the pure worklist
# of stored weights that always took one. Config validation refused the
# others before the marker existed, so a kernel outside the repository names
# a panel on them only where it reads 1. (A program that stores into
# callers' tensors takes one behind the launch guard where
# ``worklist_program.GROUPED_WORKLIST_GUARDED_PROGRAM`` reads 1.)
GROUPED_NAMED_MN_PANEL = 1

GROUPED_PANEL_ALTERNATE_KEY = "tcgen05_grouped_l2_swizzle_alternate"
GROUPED_PANEL_RATIO_KEY = "tcgen05_grouped_l2_swizzle_mn_ratio"
GROUPED_PANEL_RATIO_CHOICES = (None, 1, 2, 3, 4, 8, 16)
# A panel walks the row tiles of a group in the order of their index, and the
# workers of a launch are a window of neighbouring tiles: a few adjacent row
# tiles at any moment. With this option the panel takes a group's row tiles
# alternately from the first and the second half of its rows
# (``grouped_mixed_row_tile``). Where the rows of a group cost differently in
# runs longer than that window (a row placement whose first rows stay on this
# device and whose last rows go to another one), the window then holds both
# kinds at any time and the cheap rows run under the time of the costly ones.
# Same tiles and values, another order: only a config that names a panel
# takes it. The order is added to the panels a bind had, so it also needs
# what everything that is added needs: static shapes, every tensor proven
# within the reach of the row indices, and a destination whose base is
# proved and whose last row is known to fit the index type
# (``repair._normalize_grouped_mixed_rows``).
GROUPED_MIXED_ROWS_KEY = "tcgen05_grouped_mixed_rows"
# Kernels outside the repository ask for the mixed row order only where this
# reads 1.
GROUPED_MIXED_ROWS = 1


def grouped_mixed_row_tile(position: int, row_tiles: int) -> int:
    """Row tile a panel of ``row_tiles`` row tiles runs at ``position``.

    Position ``2 * i`` runs row tile ``i`` and position ``2 * i + 1`` row tile
    ``(row_tiles + 1) // 2 + i``: every row tile once, any window of
    positions half from each half of the rows. The device code is this
    expression on the panel's row index (``tcgen05/scheduler_pids``).
    """
    return (position >> 1) + (position & 1) * ((row_tiles + 1) >> 1)


def grouped_panel_ratio_index_domain(
    columns: int, tile_n: int, cluster_n: int, ratio: int
) -> bool:
    """Bound the static M/N decision threshold before emitting Int32 math."""
    limit = (1 << 31) - 1
    if min(columns, tile_n, cluster_n, ratio) <= 0:
        return False
    width = tile_n * cluster_n
    if columns + width - 1 > limit:
        return False
    n_clusters = (columns + width - 1) // width
    return ratio * n_clusters <= limit


def grouped_device_panel_index_domain(
    groups: int,
    rows: int,
    columns: int,
    tile_m: int,
    tile_n: int,
    cluster_n: int,
) -> bool:
    """Bound SDK group prefixes, ceiling divisions and every panel product.

    A live interval has at most ``rows`` rows: it is clipped to ``rows``, or,
    for a worklist that places its rows, clipped in front only, to a start in
    ``[0, rows]`` and at most ``rows`` rows (those behind the packed operand
    are stored from zeros). A matched group has positive M/N cluster counts,
    and its panel span is at most their product. The worst group prefix also
    fits Int32 even if live intervals overlap.
    """
    limit = (1 << 31) - 1
    if min(groups, rows, columns, tile_m, tile_n, cluster_n) <= 0:
        return False
    cluster_width = tile_n * cluster_n
    if (
        rows * columns > limit
        or rows + tile_m - 1 > limit
        or columns + cluster_width - 1 > limit
    ):
        return False
    m_clusters = (rows + tile_m - 1) // tile_m
    n_clusters = (columns + cluster_width - 1) // cluster_width
    return groups * m_clusters * n_clusters <= limit
