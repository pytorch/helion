"""Trace-time facts of a grouped tcgen05 worklist's program epilogue.

The epilogue of a worklist whose stored value is a program of the accumulator
(``tcgen05/worklist_program.py``; rendered by
``tcgen05/worklist_program_store.py``) computes on the registers of the lane
that loaded them.  The planner needs to know which accumulator elements one
lane holds, and the kernel it renders must hold them there:

* :func:`lane_registers` reads it from the TMEM load itself: the offsets, in
  rows and columns of the contraction's tile, of every register of a lane
  from its first one, and the step from one residency subtile to the next.
  The planner asks on the CPU, for the load its kernel will build; the kernel
  asserts the same answer while it is traced (:func:`lanes_hold`).

Every lane has the same offsets: the load's partition is one layout, sliced
by the lane, so only the element of the first register differs.  The kernel
reads that element from its own slice.
"""

from __future__ import annotations

import cutlass.cute as cute
from cutlass.utils.gemm.sm100 import transform_partitioned_tensor_layout

Offsets = tuple[tuple[int, int], ...]


def lane_registers(
    tiled_mma: cute.TiledMma,
    tiled_copy: cute.TiledCopy,
    tile_shape: tuple[int, int],
    epi_tile: cute.Tile,
) -> tuple[Offsets, tuple[int, int]] | None:
    """The register offsets of an epilogue lane and its subtile step.

    Element ``i`` of the first value is the (row, column) of the lane's
    register ``i`` minus that of its register 0, in the tile of
    ``tile_shape``; the second is the (row, column) step between the first
    registers of consecutive subtiles ((0, 0) when the tile has one).  None
    when the load has no such form: the subtiles do not repeat one layout a
    fixed step apart.
    """
    identity = cute.make_identity_tensor(tile_shape)
    tile = transform_partitioned_tensor_layout(
        tiled_mma.get_slice(0).partition_C(identity)
    )
    cells = tiled_copy.get_slice(0).partition_D(cute.flat_divide(tile, epi_tile))
    cells = cute.group_modes(cells, 3, cute.rank(cells))
    subtiles = cute.size(cells.shape, mode=[3])
    offsets: Offsets | None = None
    step = (0, 0)
    origin = (0, 0)
    for subtile in range(subtiles):
        run = cells[(None, None, None, subtile)]
        if not (cute.is_static(run.iterator) and cute.is_static(run.layout)):
            return None
        first = (int(run[0][0]), int(run[0][1]))
        found = tuple(
            (int(run[index][0]) - first[0], int(run[index][1]) - first[1])
            for index in range(cute.size(run))
        )
        if offsets is None:
            offsets, origin = found, first
        elif found != offsets:
            return None
        if subtile == 1:
            step = (first[0] - origin[0], first[1] - origin[1])
        if first != (origin[0] + subtile * step[0], origin[1] + subtile * step[1]):
            return None
    if offsets is None:
        return None
    return offsets, step


def lanes_hold(
    tiled_mma: cute.TiledMma,
    tiled_copy: cute.TiledCopy,
    tile_shape: tuple[int, int],
    epi_tile: cute.Tile,
    offsets: Offsets,
) -> bool:
    """Whether the lanes of this kernel's TMEM load hold the registers at
    ``offsets``, the ones its epilogue program was planned on."""
    found = lane_registers(tiled_mma, tiled_copy, tile_shape, epi_tile)
    return found is not None and found[0] == offsets
