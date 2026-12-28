"""The loops of a CuTe kernel that a config lays out on threads, as
``HeuristicSearch`` steps them (``LoopAxis``).

A tile block has a size (``block_sizes``), a thread count (``num_threads``)
and, for the lane loop each thread walks its share of the tile in when the
tile has more elements than threads, a vector width (``cute_vector_widths``).
A reduction row has the same three: its chunk (``reduction_loops``: the
whole row, padded to a power of two, where the chunk is the row's length or
more, and for a row no config rolls), its threads and the width of its lane
loop. A width that does not divide the lane loop is dropped
(``PerThreadNDTileStrategy``, ``looped_reduction_lanes``).

A tile block runs on the thread count its config gives it (the config
repair settles a count the launch cannot take). A reduction row does not:
code generation halves its count until the row fits in a block beside the
tiles and the reductions before it (``fit_reduction_threads``, and
``fit_rolled_threads`` for a rolled row that a reduction reduces), and the
config keeps the count it asked for. So a row's axis names the block's
threads as its ``thread_limit``: where the counts of a config multiply to
more, the search reads no lane loop off the row, and neither fits its width
nor steps it. That counts every axis of the kernel, sibling loops too, as
``adjust_reduction_thread_count`` counts every strategy; it also counts the
reductions after the row, which only makes the search read fewer rows. Two
more take threads beside a row without being an axis. A tile with a fixed
block size (``hl.tile(m, block_size=32)``) has no thread count to search,
and runs on up to a thread per element: the limit is what such tiles leave
of a block (``row_thread_limit``). And a block that packs several grid
tiles (``cute_tiles_per_block``) runs each on threads of its own: the row's
axis names that knob among its ``thread_factors``. (Where the pack has no
tile to hold side by side the code ignores it, and the search reads fewer
rows.)

A row that a config holds whole (``reduction_loops``: None, the persistent
row) on more threads than a warp keeps that count where each thread reads
one vector (its width is its lane loop), and where its registers hold the
row or a tile of it. Any other runs on one warp
(``CutePersistentReductionEmitter.plan_synthetic_lanes``), where its lane
loop is the row over 32 threads, and the config keeps its thread count. So
the axis of such a row names as its ``folded`` the size that stands for the
whole row, the warp and the widths the one-warp row reads
(``folded_row_widths``): a width step there is a step to the one-warp row,
and the search leaves it a width that row reads. A row the code masks (its
length is no power of two) reads no width when it is held whole, and names
no fold; neither does a row of more than ``MAX_VECTOR_ROW_LANES`` lanes on
a warp, nor a slice that threads move in packets (``takes_slice_packets``),
which combine nothing and keep their count.
The widths are the ones config normalization takes such a row to read
(``_cute_reduction_plans``). Like it, they do not know the rows that
keep their threads, which no config records: a resident row, which reads
its width clamped to its lane loop (``ResidentReductionLayout``), a
register tile's row, which walks scalar lanes, and a partner's, which reads
one vector per thread only where its width is its lane loop and otherwise
walks scalar lanes. There a width the search leaves for the one-warp row
is read as the lane loop's own width, or not at all.

Automatic threads are read as one per element, up to the most the knob
searches. The planner can give a tile fewer (an axis of an N-D tile it runs
on one thread, an automatic row fitted beside the tiles): the search then
reads one element per thread where the code has a lane loop, and leaves the
width alone.

The three lists order the blocks differently (the widths have the reduction
rows first, the thread counts the tile blocks), so an axis is put together
by block id.

A tile loop over several dims that a config flattens (``flatten_loops``) is
one loop: the product of its blocks on the product of their threads, with
one lane loop, read at the width of the last block of the loop
(``PerThreadFlattenedTileStrategy``), which every axis of the loop names as
its ``merged_width``. That block need not be the last axis, nor an axis at
all: the thread counts list the blocks in the order of their ids
(``hl.register_block_size`` numbers them as they are registered, not as the
loop takes them), and a block with a fixed size has a width and no thread
count; it is read as one element per thread. The planner lays some loops
out N-D whatever their ``flatten_loops`` entry says
(``cute_nd_tile_loops``): those stay one axis per block.

A kernel with a matmul has no axes. The threads of its tiles are the MMA's
layout, which the planner and the config repair derive from the block sizes,
so a step of them is another layout or none; on the matmul kernels of the
autotune study the steps took a config or two that read level with the
incumbent and never one that was faster.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

from ...._utils import next_power_of_2
from ....autotuner.heuristic_policy import LoopAxis
from ..reduction_lanes import WARP_THREADS
from ..reduction_lanes import fits_row_packets
from ..reduction_lanes import takes_slice_packets
from ..reduction_lanes import whole_vector_lanes
from ..thread_budget import MAX_THREADS_PER_BLOCK

if TYPE_CHECKING:
    from ....autotuner.block_id_sequence import BlockIdSequence
    from ....autotuner.config_spec import ConfigSpec


def row_thread_limit(config_spec: ConfigSpec) -> int:
    """The threads of a block that the loops with a thread count share: a
    block's threads over those of the tiles with a fixed block size, each on
    up to a thread per element. One where a fixed size is not a static int:
    its threads are not known here, and a row is then read only where no
    loop asks for more than a thread."""
    if config_spec.cute_tile_symbolic_fixed_blocks:
        return 1
    limit = MAX_THREADS_PER_BLOCK
    for size in config_spec.cute_tile_fixed_block_sizes.values():
        limit //= max(size, 1)
    return max(limit, 1)


def folded_row_widths(
    config_spec: ConfigSpec, block_id: int, extent: int
) -> tuple[int, ...]:
    """The widths that the unmasked row ``block_id`` of ``extent`` elements
    reads when it is held whole on one warp: those that divide its lane
    loop, of at most ``MAX_VECTOR_ROW_LANES`` lanes (``whole_vector_lanes``),
    as one vector per thread or, where the row is not scanned, as several
    that each fit a packet (``fits_row_packets``)."""
    lanes = extent // WARP_THREADS
    widths = []
    width = 2
    while width <= lanes:
        if whole_vector_lanes(lanes, width) and (
            lanes == width
            or (
                block_id not in config_spec.cute_scanned_block_ids
                and fits_row_packets(
                    config_spec.cute_row_itemsizes.get(block_id),
                    width,
                    config_spec.target_device_capability,
                )
            )
        ):
            widths.append(width)
        width *= 2
    return tuple(widths)


def cute_loop_axes(config_spec: ConfigSpec) -> tuple[LoopAxis, ...]:
    """One axis per block with a thread count, in the order of
    ``num_threads``. None for a kernel with a matmul."""
    if config_spec.matmul_facts:
        return ()

    def coordinate(
        key: str, sequence: BlockIdSequence[Any], block_id: int
    ) -> tuple[str, int] | None:
        if block_id not in sequence.valid_block_ids():
            return None
        return key, sequence.block_id_to_index(block_id)

    # The switch of each flattened loop's blocks, and the width its one lane
    # loop is read at: its last block's.
    flattened = {
        block_id: (
            ("flatten_loops", position),
            coordinate(
                "cute_vector_widths",
                config_spec.cute_vector_widths,
                loop.block_ids[-1],
            ),
        )
        for position, loop in enumerate(config_spec.flatten_loops)
        if tuple(loop.block_ids) not in config_spec.cute_nd_tile_loops
        for block_id in loop.block_ids
    }
    row_threads = row_thread_limit(config_spec)
    axes = []
    for position, threads in enumerate(config_spec.num_threads):
        block_id = threads.block_id
        size = coordinate("block_sizes", config_spec.block_sizes, block_id)
        extent = thread_limit = 0
        thread_factors: tuple[tuple[str, int | None], ...] = ()
        folded = None
        if size is None:
            # A reduction row: every tile block has a block size.
            size = coordinate("reduction_loops", config_spec.reduction_loops, block_id)
            extent = next_power_of_2(threads.size_hint)
            thread_limit = row_threads
            thread_factors = (("cute_tiles_per_block", None),)
            widths = folded_row_widths(config_spec, block_id, extent)
            if (
                threads.size_hint == extent
                and widths
                and not takes_slice_packets(config_spec, block_id)
            ):
                # The largest chunk stands for the row held whole (a row no
                # config rolls is always held so).
                whole = (
                    extent
                    if size is None
                    else config_spec.reduction_loops.block_id_lookup(block_id)
                    ._flat_fragment(config_spec)
                    .high
                )
                folded = (whole, WARP_THREADS, widths)
        merged, merged_width = flattened.get(block_id, (None, None))
        axes.append(
            LoopAxis(
                threads=("num_threads", position),
                size=size,
                width=coordinate(
                    "cute_vector_widths", config_spec.cute_vector_widths, block_id
                ),
                extent=extent,
                merged=merged,
                merged_width=merged_width,
                thread_limit=thread_limit,
                thread_factors=thread_factors,
                folded=folded,
            )
        )
    return tuple(axes)
