"""Device helpers of a grouped tcgen05 worklist's placed store.

The epilogue of a worklist whose rows are placed through a table
(``grouped_row_placement``; rendered by ``tcgen05/row_placement_store.py``)
stages each epilogue subtile in shared memory and stores it to the rows'
destinations itself, in 16-byte chunks:

* :func:`lanes_own_rows` is the trace-time proof the store rests on: every
  register run of an epilogue lane holds consecutive columns of one row;
* :func:`staged_row_addresses` reads, once per output tile and ahead of the
  accumulator wait, the route and the owner (:func:`row_address`) of the rows
  whose chunks a lane will store;
* :func:`stage_lane` copies a lane's registers to its slot of the staged
  subtile, and :func:`store_staged_rows` then stores chunk ``lane + pass *
  lanes`` of the subtile: consecutive lanes store consecutive 16-byte chunks
  of one staged run, so one store instruction of a warp writes whole cache
  lines of a row.  A destination behind a link (a peer device's memory) is
  written in a quarter of the transactions that way.
"""

from __future__ import annotations

from typing import cast

import cutlass
import cutlass.cute as cute
from cutlass.utils.gemm.sm100 import transform_partitioned_tensor_layout


def lanes_own_rows(
    tiled_mma: cute.TiledMma,
    tiled_copy: cute.TiledCopy,
    tile_shape: tuple[int, int],
    epi_tile: cute.Tile,
    ctas: int,
    packet: int,
) -> bool:
    """Whether every epilogue lane's registers hold one row of the tile.

    Evaluated while the kernel is traced, for each CTA of the tile and each
    lane of the TMEM load: in every epilogue subtile the lane's registers are
    whole ``packet``-column runs of consecutive columns of one row, starting
    on a ``packet`` boundary, and the row is the same in every subtile.  The
    placed store addresses a lane's registers from its row's destination
    alone, so anything else would write another row's values there.
    """
    identity = cute.make_identity_tensor(tile_shape)
    for cta in range(ctas):
        tile = transform_partitioned_tensor_layout(
            tiled_mma.get_slice(cta).partition_C(identity)
        )
        subtiles = cute.flat_divide(tile, epi_tile)
        for lane in range(tiled_copy.size):
            cells = tiled_copy.get_slice(lane).partition_D(subtiles)
            cells = cute.group_modes(cells, 3, cute.rank(cells))
            row = None
            for subtile in range(cute.size(cells.shape, mode=[3])):
                run = cells[(None, None, None, subtile)]
                if not (cute.is_static(run.iterator) and cute.is_static(run.layout)):
                    return False
                first_row, first_column = run.iterator
                layout = cute.coalesce(run.layout)
                if (
                    cute.rank(layout) != 1
                    or layout.stride != cute.E(1)
                    or cute.size(layout) % packet
                    or first_column % packet
                    or (row is not None and first_row != row)
                ):
                    return False
                row = first_row
    return True


@cute.jit
def row_address(
    routes: cute.Tensor,
    owners: cute.Tensor,
    first: cute.Tensor,
    second: cute.Tensor,
    group: cutlass.Int32,
    row: cutlass.Int32,
    live_rows: cutlass.Int32,
    slots: int,
    tag_stride: int,
    row_bytes: int,
) -> cutlass.Int64:
    """The address of the destination row of ``row`` of ``group``, or 0.

    ``routes[group, row]`` is ``peer * slots + slot``; the row has a
    destination when that code is in ``[0, 2 * slots)`` and the slot's owner
    ``owners[peer, slot]`` names this row (``group * tag_stride + row``).  A
    slot has one owner: while the destinations are disjoint from each other
    and from the tables, no two rows get the same address
    (``grouped_row_placement`` gives the condition under which the stores do
    not race).  Rows at or past ``live_rows`` (the end of the group's rows)
    read neither table, nor do rows at or past ``tag_stride``, the width of
    ``routes``: they have no destination.  Both count rows as the source
    does, from the group's start.
    """
    address = cutlass.Int64(0)
    if row < live_rows and row < tag_stride:
        code = cutlass.Int32(routes[group, row])
        if code >= 0 and code < 2 * slots:
            peer = cutlass.Int32(0)
            base = cast("cute.Pointer", first.iterator).toint()
            if code >= slots:
                peer = cutlass.Int32(1)
                base = cast("cute.Pointer", second.iterator).toint()
            slot = code - peer * slots
            if cutlass.Int32(owners[peer, slot]) == group * tag_stride + row:
                address = base + cutlass.Int64(slot) * row_bytes
    return address


def subtile_elements(epi_tile: tuple[int | cute.Layout, ...]) -> int:
    """The elements of one epilogue subtile of a CTA (trace time)."""
    total = 1
    for mode in epi_tile:
        total *= mode if isinstance(mode, int) else cute.size(mode)
    return total


@cute.jit
def staged_row_addresses(
    addresses: cute.Tensor,
    tiled_copy: cute.TiledCopy,
    coordinates: cute.Tensor,
    lane: cutlass.Int32,
    lanes: int,
    tile_row: cutlass.Int32,
    routes: cute.Tensor,
    owners: cute.Tensor,
    first: cute.Tensor,
    second: cute.Tensor,
    group: cutlass.Int32,
    live_rows: cutlass.Int32,
    slots: int,
    tag_stride: int,
    row_bytes: int,
) -> None:
    """Fill ``addresses`` with the destination rows of this lane's passes.

    In pass ``p`` the lane stores a chunk of the run that lane ``(lane + p *
    lanes) // passes`` staged (:func:`store_staged_rows`); ``coordinates`` is
    the CTA's subtile-divided (row, column) tensor, so that lane's slice
    names the run's row.  ``addresses[p]`` is :func:`row_address` of it.
    """
    passes = cute.size(addresses)
    for step in cutlass.range_constexpr(passes):
        staged = (lane + cutlass.Int32(step * lanes)) // cutlass.Int32(passes)
        cells = tiled_copy.get_slice(staged).partition_D(coordinates)
        cells = cute.group_modes(cells, 3, cute.rank(cells))
        addresses[step] = row_address(
            routes,
            owners,
            first,
            second,
            group,
            tile_row + cells[(0, 0, 0, 0)][0],
            live_rows,
            slots,
            tag_stride,
            row_bytes,
        )


@cute.jit
def stage_lane(
    stage: cute.Tensor,
    values: cute.Tensor,
    lane: cutlass.Int32,
    packet: int,
    atom: cute.CopyAtom,
) -> None:
    """Copy a lane's registers to slot ``lane`` of the staged subtile."""
    elements = cute.size(values)
    registers = cast("cute.Pointer", values.iterator)
    slot = cast("cute.Pointer", stage.iterator)
    base = lane * cutlass.Int32(elements)
    for index in cutlass.range_constexpr(elements // packet):
        cute.copy(
            atom,
            cute.make_tensor(registers + index * packet, cute.make_layout(packet)),
            cute.make_tensor(
                slot + cute.assume(base + cutlass.Int32(index * packet), divby=packet),
                cute.make_layout(packet),
            ),
        )


@cute.jit
def store_staged_rows(
    stage: cute.Tensor,
    addresses: cute.Tensor,
    tiled_copy: cute.TiledCopy,
    coordinates: cute.Tensor,
    lane: cutlass.Int32,
    lanes: int,
    subtile: cutlass.Int32,
    tile_column: cutlass.Int32,
    columns: int,
    dtype: type[cutlass.Numeric],
    align: int,
    packet: int,
    atom: cute.CopyAtom,
) -> None:
    """Store this lane's chunks of the staged subtile at their rows.

    The subtile holds ``lanes`` runs of ``passes * packet`` elements, one a
    lane (:func:`stage_lane`).  In pass ``p`` the lane stores chunk ``lane +
    p * lanes``: ``packet`` elements of the run of lane ``chunk // passes``,
    to that run's row (``addresses[p]``, 0 for a row without a destination)
    at the run's columns of the tile.  Chunks that start at or past
    ``columns`` (whole packets: a worklist's width is a multiple of 32) are
    the part of the last column tile outside the destination and are not
    stored.
    """
    passes = cute.size(addresses)
    elements = passes * packet
    element_bytes = dtype.width // 8
    for step in cutlass.range_constexpr(passes):
        chunk = lane + cutlass.Int32(step * lanes)
        staged = chunk // cutlass.Int32(passes)
        piece = chunk - staged * cutlass.Int32(passes)
        cells = tiled_copy.get_slice(staged).partition_D(coordinates)
        cells = cute.group_modes(cells, 3, cute.rank(cells))
        column = (
            tile_column
            + cells[(None, None, None, subtile)][0][1]
            + piece * cutlass.Int32(packet)
        )
        address = addresses[step]
        # Built ahead of the tests: inside a traced branch the static sizes
        # and alignments below would no longer be constants.
        source = cute.make_tensor(
            cast("cute.Pointer", stage.iterator)
            + cute.assume(
                staged * cutlass.Int32(elements) + piece * cutlass.Int32(packet),
                divby=packet,
            ),
            cute.make_layout(packet),
        )
        target = cute.make_tensor(
            cute.make_ptr(
                dtype,
                address + cutlass.Int64(column) * cutlass.Int64(element_bytes),
                cute.AddressSpace.gmem,
                assumed_align=align,
            ),
            cute.make_layout(packet),
        )
        if address != cutlass.Int64(0) and column < cutlass.Int32(columns):
            cute.copy(atom, source, target)
