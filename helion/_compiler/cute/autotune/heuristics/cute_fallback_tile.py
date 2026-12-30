from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import NamedTuple

import torch

from ....._utils import cdiv
from ....._utils import next_power_of_2
from ....._utils import prev_power_of_2
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...emitters.lane_packets import _CUTE_VECTOR_DTYPES
from ...emitters.lane_packets import _cute_is_unroll_dtype
from ...reduction_lanes import WARP_THREADS
from .cute import _cute_static_block_extent
from .cute import _seq_config_list
from .cute_nest_storage import lanes_may_reorder

if TYPE_CHECKING:
    from .....autotuner.config_spec import MemoryOpFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


class _Access(NamedTuple):
    """A load or store of a named tensor."""

    kind: str
    itemsize: int
    #: Whether the tensor's dtype is one the lowering loads as packets
    #: (``_cute_vector_load_ctx``): a 64-bit or an unsigned byte tensor is
    #: loaded one element at a time whatever the vector width.  Its stores
    #: are packets at the widths and alignments the lowering accepts
    #: (``LanePacketEmitter.flush_store``); the layout was fitted before
    #: that and takes no packets for them.
    packs: bool
    #: The tile axis each subscript runs over, also through a scaled or
    #: shifted index (``x[2 * tile.index + 1]``); ``None`` for any other,
    #: and for one that picks an element for the whole tile
    #: (``_runs_over``).
    axes: tuple[int | None, ...]
    #: Those of ``axes`` whose subscript is the tile itself, or one shifted
    #: by a constant (a scaled index is none: ``subscript_index_scale``).
    tiles: tuple[int | None, ...]
    strides: tuple[int, ...]
    extents: tuple[int, ...]

    def dense_along(self, block_id: int, extent: int) -> bool:
        """Whether the access reads or writes consecutive elements along
        the tile axis ``block_id``, all of that axis and no more: the tile
        is the subscript of the tensor's stride-1 dim, and that dim is as
        long as the axis."""
        position = self.axes.index(block_id)
        return (
            self.tiles[position] == block_id
            and self.strides[position] == 1
            and self.extents[position] == extent
        )


def nest_extents(env: CompileEnvironment) -> dict[int, int] | None:
    """The static extent of every tile axis (block id) of a kernel that is one
    nest of tile loops, with a thread and a vector slot on every axis and
    nothing else to lay out; ``None`` for any other kernel."""
    spec = env.config_spec
    ids = [item.block_id for item in spec.block_sizes]
    grid = spec.kernel_grid_fact
    if (
        not ids
        or grid is None
        or len(grid.roots) != 1
        # A tile loop inside the grid's, and a tile the search does not
        # size.
        or sorted(grid.roots[0].block_ids) != sorted(ids)
        # A reduction loop and a slice walked beside the tiles have
        # slots of their own, and a tensor-core kernel has none.
        or set(spec.num_threads.valid_block_ids()) != set(ids)
        or set(spec.cute_vector_widths.valid_block_ids()) != set(ids)
    ):
        return None
    if len(ids) > 1 and (
        not spec.supports_config_key("loop_orders")
        or len(spec.loop_orders) != 1
        or sorted(spec.loop_orders[0].block_ids) != sorted(ids)
    ):
        return None
    extents: dict[int, int] = {}
    for block_id in ids:
        extent = _cute_static_block_extent(env, block_id)
        # Thread counts the search surface pins take no seed.  Those it
        # floors at a warp do (``CuteFallbackTileHeuristic.get_seed_configs``
        # has their one case without a seed).
        if extent is None or spec.search_surface.pins_thread_knobs(spec, block_id):
            return None
        extents[block_id] = extent
    return extents


class _TileNest(NamedTuple):
    """A nest of tile loops as the fallback seed lays it out."""

    #: The tile axes (block ids), the outermost in memory first: by the
    #: strides of the first load that follows every axis with a stride on
    #: each (an expanded dim has none), of the first such store in a kernel
    #: without one, in source order where neither exists.
    order: tuple[int, ...]
    #: The static extent of every axis.
    extents: dict[int, int]
    #: Elements of a packet along the stride-1 axis (the last of ``order``);
    #: 1 where the accesses along it take none.
    packet: int


def _runs_over(env: CompileEnvironment, subscript: object, block_id: int) -> bool:
    """Whether ``subscript`` runs over the elements of the tile
    ``block_id``: the tile itself, or an index tensor with a dim of its
    block (``tile.index``, shifted, scaled or computed from)."""
    if not isinstance(subscript, torch.fx.Node):
        return False
    symbol = env.block_sizes[block_id].symbol()
    value = subscript.meta.get("val")
    if isinstance(value, torch.SymInt):
        return value._sympy_() == symbol
    return isinstance(value, torch.Tensor) and any(
        isinstance(size, torch.SymInt) and symbol in size._sympy_().free_symbols
        for size in value.shape
    )


def _subscripts_over_tiles(
    env: CompileEnvironment, device_ir: DeviceIR
) -> dict[MemoryOpFact, tuple[bool, ...]]:
    """For each load and store fact, which of its subscripts run over the
    tile the fact names for them (``_runs_over``).  A fact names a tile's
    axis for ``tile.begin``, ``tile.end`` and ``tile.id`` too, which pick one
    element for the whole tile: nothing spreads over the tile there, and
    codegen gives no threads to an axis that is only read so."""
    # The heuristics are imported while ``device_ir`` still is.
    from ....device_ir import MEMORY_OP_FACT_META

    over: dict[MemoryOpFact, tuple[bool, ...]] = {}
    for graph_info in device_ir.graphs:
        for node in graph_info.graph.nodes:
            for fact in node.meta.get(MEMORY_OP_FACT_META, ()):
                index = node.args[1] if len(node.args) >= 2 else None
                if not isinstance(index, (list, tuple)):
                    continue
                # The subscripts the fact's tuples hold, in their order, of
                # an index without a ``None`` (``_subscripts_add_an_axis``):
                # a ``None`` has a position here and no entry there.
                subscripts = [
                    subscript
                    for position, subscript in enumerate(index)
                    if not isinstance(subscript, int) and position < fact.ndim
                ]
                blocks = [
                    tile if tile is not None else affine
                    for tile, affine in zip(
                        fact.subscript_block_ids,
                        fact.subscript_affine_block_ids,
                        strict=True,
                    )
                ]
                if len(subscripts) == len(blocks):
                    over[fact] = tuple(
                        block_id is not None and _runs_over(env, subscript, block_id)
                        for subscript, block_id in zip(subscripts, blocks, strict=True)
                    )
    return over


def _subscripts_add_an_axis(device_ir: DeviceIR) -> bool:
    """Whether a load or a store of a named tensor has a ``None`` among its
    subscripts.  The ``None`` takes a position of the index and no dim of
    the tensor, so the fact has no entry for it (``utils.fact_subscripts``),
    and ``_subscripts_over_tiles`` pairs a fact's entries with the
    subscripts by position: behind the ``None`` it would hold every entry
    against the subscript ahead of its own.  ``out[None, tile_n, tile_c]``
    would read as a store that runs over neither tile, and the layout would
    be drawn from accesses the kernel does not make.  A subscripted
    ``tile.index`` names no tensor, with the ``None`` or without."""
    # The heuristics are imported while ``device_ir`` still is.
    from ....device_ir import MEMORY_OP_FACT_META

    for graph_info in device_ir.graphs:
        for node in graph_info.graph.nodes:
            index = node.args[1] if len(node.args) >= 2 else None
            if (
                isinstance(index, (list, tuple))
                and any(subscript is None for subscript in index)
                and any(
                    fact.tensor_name is not None
                    for fact in node.meta.get(MEMORY_OP_FACT_META, ())
                )
            ):
                return True
    return False


def _dividing(extent: int, want: int) -> int:
    """The largest power of two up to ``want`` that divides ``extent``."""
    size = prev_power_of_2(want)
    while size > 1 and extent % size:
        size //= 2
    return size


class CuteFallbackTileHeuristic(AutotunerHeuristic):
    """One generic seed for a nest of tile loops that no heuristic seeded.

    The search of a kernel without a seed starts from the default config
    alone: a thread per element on the first tile axes, every load one
    element, CTAs of up to 1024 threads.  Two kernels of the benchmark
    corpus are such nests: a max-unpool that adds each element of a
    channels-last ``[64, 112, 112, 64]`` gradient into an ``[N, C, plane]``
    buffer (a kernel with an atomic has no pointwise fact), and a
    relative-position bias over ``[8, 1024, 1024, 8]`` whose stride-1 axis,
    eight heads, is one packet wide (the pointwise heuristic has no tile
    seed for such an axis and does not flatten a nest that reads its tile
    indices).

    ``postprocess_seed_configs`` plants the seed where the seed list is
    empty, as the lead seed; the default config is not touched.  It lays
    the nest out by where its memory is contiguous:

    * The tile axes are ranked by address: by the strides of the first load
      that follows every axis with a stride on each (an expanded dim has
      none, and would rank its axis innermost), of the first such store in
      a kernel without one, in source order where neither exists.
    * A thread works a run along the innermost of them, the stride-1 axis:
      ``RUN_PACKETS`` packets of ``PACKET_BYTES`` where the accesses along
      it are dense and of a dtype the lowering takes as packets (``_nest``
      has the rule), single elements where they are strided or gathered,
      run along a dim that is longer or shorter than the axis, or are of
      another dtype.  A packet is the widest of the axis's vector widths
      that divides the axis and is within its largest block.  An
      ``extra_mask`` is not read: a load under one that differs within a
      packet keeps the packets' layout and renders element by element.
    * A CTA is two warps where the axes have them.  The threads lie on the
      stride-1 axis, a run of packets or an element each; the threads a
      narrow axis leaves over (64 bf16 channels are four runs) lie on the
      next axes outward, one element each.  A thread axis takes the largest
      power of two, up to the threads it is to have, that divides it, and
      no less than the block the search starts the axis at.  Packets keep
      the block of their threads' runs where under half of it divides: a
      packet has to divide the axis, the block does not (958 fp32 elements
      are 64 threads of two 2-element packets in blocks of 256).  An axis
      one run covers (eight heads, nine taps) is its thread's lanes, and
      the threads start on the next axis.
    * No seed where that leaves the CTA under one warp: a nest of fewer
      runs than a warp has threads, and a nest whose axes no power of two
      divides (odd extents) and whose grid is small enough for the search
      to start those axes at an element or two.  The divisors would lay
      such a nest out as CTAs of one to 16 threads; its search starts from
      the default config, as it does without this heuristic.  Nor where the
      layout's grid is more than a launch takes (``GRID_CTAS``): the blocks
      a thread walks are below the floors that bound the grids of the
      search's own configs.
    * No seed where the layout is the default config's.  The search floors
      the block and the thread counts of a 1-D pointwise nest of more than
      a warp at a warp (``floor_single_axis_pointwise_warp_search``), so
      the block it starts at is the default block.  At an odd extent no
      power of two divides the axis and the layout keeps that block; where
      it is within two warps a thread has one element of it, the code that
      the default config's automatic thread count gives.  A kernel that bounds
      the block above two warps gets the seed
      (``hl.register_block_size(128, 256)``: 64 threads of two elements),
      whose thread count, one or two warps, is among those the search
      takes.  So does an axis shorter than the block the kernel registers
      (33 elements under that bound): the layout is a block of 64 with a
      thread to each element, and every config raises the block to the
      registered 128, so the seed is taken at another block than it names
      and is not the default config's code either.
    * The thread walks every other axis: one element of each where it holds
      a run of packets, and where it holds single elements the axes'
      floors, up to ``RUN_ELEMENTS`` in all.  A run of packets so puts the
      blocks below the floor the search starts at
      (``ConfigSpec.raise_grid_block_minimums``), as the pointwise
      heuristic's tile seeds are.  A thread whose block the kernel bounds
      below a run walks the rest of the run on the other axes.
    * The loop order, which is the order of the grid's digits and of the
      thread index, has the thread axes beside the stride-1 axis first,
      innermost first, then the walked axes, innermost first: a warp runs
      along the axis next to the stride-1 axis, and the grid walks that
      axis fastest and the outermost axis slowest.  The stride-1 axis is
      last, which also nests the lane loops: a lane loop inside the
      packets renders them element by element.

    Measured on B200, as the time of a config over that of the best config
    any earlier search of the kernel found, both read in one process.

    The scatter (the default config reads 3.1): the seed, 16 threads on the
    width by four on the channels, reads 0.95.  With the batch and the
    height walked at their floors of 4 and 8 it reads 1.10 (11 CTAs per SM,
    32 runs to a thread), at 2 and 2 1.02.  ``HeuristicSearch`` ends at 0.90
    of the full search's config there with the seed, at 10 timed configs
    and at 100, where it ended at 2.25 and 1.04 without.

    What the seed rests on there, from the trials of those searches around
    their choice (the seed with eight threads on the channels, about 163 us
    in a search's own readings): eight threads on the width's block of 16
    read 233 us, a width block of 32 232 to 275 and one of 8 182, a channel
    block of 32 179 to 186, the batch as the fastest grid digit 174 and
    181, and the channels ahead of the width in the loop order (a warp is
    then eight runs of channels by four widths) 229 to 276.  The adds of a
    warp have to land on consecutive elements of the buffer, which is
    contiguous along the width; the seed does not know where an atomic
    lands, and the width gets its threads because the channels are narrow.
    Not the packets: scalar loads read 161.5 us in this layout and packets
    of 2 to 16 channels 162.0 to 162.8.  They carry another layout of the
    kernel, a hand layout at 1.04 whose CTAs hold four channels (16 threads
    on the width by four on the batch, an 8-byte packet of channels and
    eight heights to a thread): scalar loads read 1.8 there, the channel
    blocks as the slowest grid digit 2.4 (a digit the seed's block of all
    64 channels does not have), its threads on the height instead of the
    width 4.3.

    The layout on kernels that have seeds, where it never fires: 24 of the
    benchmark's pointwise tile nests of one to four axes (window gathers,
    transposed stores and padded copies among them) read a geomean of 1.9
    with it, 13 with the default config and 1.3 with the best of the three
    seeds read beside it.  It beat the default config on every one and
    was at or ahead of that seed on five.  It is a fallback, not a family's
    seed: single elements read 2.1 to 8.5 (nine taps on six million rows),
    a dense 1-D fill 1.9 (two warps a CTA are few for a stream: 256 threads
    read 1.45).  The rules were fitted on these kernels: three earlier
    forms each lost to the default config on one of them, which is where
    three of the rules come from.  A nine-wide axis tiled one element a CTA
    read 23 against 15 (the run that covers its axis), and single elements
    for a kernel with a gather beside a dense load 9.5 against 7.4 (packets
    beside a gather).  All 64 threads on a 289-wide axis in a block of 64
    read 11.6 against 5.0, on a kernel that stores transposed; the blocks
    that divide, with the floors, put eight threads on that axis and eight
    on the next, and read 2.5.  The same block of 64 with four threads on
    the next axis as well read 3.6, so what lost was a CTA on one axis of a
    kernel that stores along another, and nothing shows that a block which
    does not divide its axis costs anything by itself.  Address order
    against source order made no difference over 14 of these kernels (2.47
    against 2.48), nor one packet to a thread against two (2.03 against
    2.00 over 19).

    Not timed: the relative-position bias, whose benchmark target is not
    run (another kernel of it faults on the device). The recorded searches
    of that kernel have no trial of the seed's form, a packet of the heads
    on each of 64 threads along the keys; their best configs keep the nest
    unflattened with 16 threads on the keys and 8 on the heads, and read
    about 1/18 of the default config. Nor any nest outside the benchmark: a
    scan of plain pointwise nests found those with an odd extent without a
    seed if a tensor has none of the ``affine_vector_io.PACKET_DTYPES``,
    such as one of bytes or of 64-bit integers (the others have
    ``cute_pointwise_vec`` seeds). The ones that get a seed here have their
    threads where the floors put them, an element to a thread, which two of
    the 24 kernels have timed (2.5 and 4.6, against 5.0 and 7.2 with the
    default config).

    No seed for a kernel that is not one nest of tiles with static extents,
    a thread and a vector slot on every axis and a load or a store along
    every axis (``_nest``): one with a reduction loop or a slice beside the
    tiles, a tile loop inside the grid's, two root grids, a tile the search
    does not size or whose thread counts it pins, tensor cores, or an axis
    that no load or store runs over.  Codegen gives such an axis no threads
    where nothing reads its elements, and the layout would count threads
    that are not launched.
    A subscript runs over a tile where it is the tile or an index over it,
    not where it picks an element for the whole tile (``tile.begin``,
    ``tile.end``, ``tile.id``); an axis that only an atomic's subscript
    follows, or a load's index that the facts resolve to no tile, is left
    out with it.

    Nor for a nest whose accesses this reading of the facts would get wrong,
    or whose lanes the lowering would run in an order that changes what the
    kernel leaves in memory: a load or a store of a named tensor with a
    ``None`` among its subscripts (``_subscripts_add_an_axis``), and a
    write, a store or an atomic
    update, that may land on an element another write lands on or a load
    reads (``cute_nest_storage.lanes_may_reorder``).
    """

    name = "cute_fallback_tile"
    backend = "cute"

    #: Threads of the CTA: two warps, and no seed under one.
    CTA_THREADS = 2 * WARP_THREADS
    #: Bytes of a packet, and packets of a thread's run along the stride-1
    #: axis.
    PACKET_BYTES = 16
    RUN_PACKETS = 2
    #: Elements of the run of a thread that takes no packets: those of a
    #: run of 16-bit packets.
    RUN_ELEMENTS = 16
    #: CTAs of the largest grid a launch takes: the seed's grid is flat, one
    #: dim of the launch.
    GRID_CTAS = 2**31 - 1

    @classmethod
    def _nest(cls, env: CompileEnvironment, device_ir: DeviceIR) -> _TileNest | None:
        """The kernel as one nest of tile loops (``nest_extents``) with a load
        or a store along every axis; ``None`` for any other kernel."""
        spec = env.config_spec
        extents = nest_extents(env)
        if extents is None:
            return None
        ids = list(extents)
        if _subscripts_add_an_axis(device_ir) or lanes_may_reorder(env, device_ir):
            return None
        over_tiles = _subscripts_over_tiles(env, device_ir)
        accesses: list[_Access] = []
        for fact in spec.memory_op_facts:
            if fact.tensor_name is None or fact.dtype is None:
                continue
            # A fact no node carries has no subscript known to run over a
            # tile.
            runs = over_tiles.get(fact) or (False,) * len(fact.subscript_block_ids)
            accesses.append(
                _Access(
                    fact.kind,
                    fact.dtype.itemsize,
                    fact.dtype in _CUTE_VECTOR_DTYPES
                    or _cute_is_unroll_dtype(fact.dtype),
                    tuple(
                        (tile if tile is not None else affine) if over else None
                        for tile, affine, over in zip(
                            fact.subscript_block_ids,
                            fact.subscript_affine_block_ids,
                            runs,
                            strict=True,
                        )
                    ),
                    tuple(
                        tile if over else None
                        for tile, over in zip(
                            fact.subscript_block_ids, runs, strict=True
                        )
                    ),
                    fact.subscript_strides,
                    fact.subscript_extents,
                )
            )
        if any(
            all(block_id not in access.axes for access in accesses) for block_id in ids
        ):
            # An axis that no load or store runs over.  Codegen gives no
            # threads to an axis whose elements nothing reads
            # (``tile_loop_inactive_block_ids``), so the threads laid on it
            # would not be launched, and it has no memory to be ranked by.
            return None
        whole = [
            access
            for access in accesses
            if all(access.axes.count(block_id) == 1 for block_id in ids)
            # An expanded dim has no stride to rank its axis by.
            and all(access.strides[access.axes.index(block_id)] for block_id in ids)
        ]
        reference = next(
            (access for access in whole if access.kind == "load"),
            whole[0] if whole else None,
        )
        # The axes in source order, as the loop has them: ``block_sizes``
        # lists a registered block ahead of the others.
        grid = spec.kernel_grid_fact
        assert grid is not None
        order = list(grid.roots[0].block_ids)
        if reference is not None:
            strides = {
                block_id: reference.strides[reference.axes.index(block_id)]
                for block_id in ids
            }
            # Stable: axes of one stride keep their source order.
            order.sort(key=lambda block_id: -strides[block_id])
        inner = order[-1]
        along = [access for access in accesses if inner in access.axes]
        dense = [
            access for access in along if access.dense_along(inner, extents[inner])
        ]
        loads = [access for access in along if access.kind == "load"]
        # The dense accesses the lowering takes as packets.
        packed = [access for access in dense if access.packs]
        packet = 1
        # Packets where every store along the axis is dense and, in a kernel
        # that loads along it, some load is a packet: a gather beside a dense
        # load stays scalar under the packets, and a kernel that only gathers
        # along the axis, or whose dense loads the lowering takes one element
        # at a time, would walk a packet's elements one by one.
        if (
            packed
            and all(access in dense for access in along if access.kind == "store")
            and (not loads or any(access in packed for access in loads))
        ):
            itemsize = max(access.itemsize for access in packed)
            choices = (
                spec.cute_vector_widths.block_id_lookup(inner)._fragment(spec).choices
            )
            largest = spec.block_sizes.block_id_lookup(inner)._fragment(spec).high
            packet = max(
                (
                    width
                    for width in choices
                    if isinstance(width, int)
                    and width * itemsize <= cls.PACKET_BYTES
                    # No packet straddles the end of the axis,
                    and extents[inner] % width == 0
                    # and none is wider than the axis's largest block: a
                    # thread that holds less than a packet loads its
                    # elements one by one.
                    and width <= largest
                ),
                default=1,
            )
        return _TileNest(tuple(order), extents, packet)

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        nest = cls._nest(env, device_ir)
        if nest is None:
            return []
        spec = env.config_spec
        ids = [item.block_id for item in spec.block_sizes]
        extents = nest.extents
        fragments = {
            block_id: spec.block_sizes.block_id_lookup(block_id)._fragment(spec)
            for block_id in ids
        }
        # Every axis starts at its floor, on one thread.
        blocks = {block_id: fragments[block_id].low for block_id in ids}
        threads = dict.fromkeys(ids, 1)
        inner = nest.order[-1]
        left = cls.CTA_THREADS
        # A thread's run along the stride-1 axis, in elements.
        run = nest.packet * cls.RUN_PACKETS if nest.packet > 1 else cls.RUN_ELEMENTS
        step = run if nest.packet > 1 else 1
        cover = min(
            next_power_of_2(extents[inner]),
            prev_power_of_2(fragments[inner].high),
        )
        one_thread = extents[inner] <= run
        if one_thread:
            # One thread's run covers the axis: the axis is its lanes, and
            # the threads start on the next axis.
            blocks[inner] = max(blocks[inner], cover)
        else:
            want = min(left * step, cover)
            size = _dividing(extents[inner], want)
            if nest.packet > 1 and 2 * size < want:
                # Packets need no block that divides the axis, only a
                # packet that does.
                size = want
            blocks[inner] = max(blocks[inner], size)
            threads[inner] = min(max(1, blocks[inner] // step), left)
            left //= threads[inner]
        thread_axes = [inner] if threads[inner] > 1 else []
        # The threads a narrow stride-1 axis leaves over: one element each
        # on the next axes outward, as many as the largest power of two
        # that divides the axis, or as its floor where that is more.  A
        # launch has three thread axes.
        for block_id in reversed(nest.order[:-1]):
            if left <= 1 or len(thread_axes) == 3:
                break
            size = _dividing(
                extents[block_id],
                min(left, prev_power_of_2(fragments[block_id].high)),
            )
            blocks[block_id] = max(blocks[block_id], size)
            threads[block_id] = min(blocks[block_id], left)
            left //= threads[block_id]
            if threads[block_id] > 1:
                thread_axes.append(block_id)
        if math.prod(threads.values()) < WARP_THREADS:
            # Fewer runs than a warp has threads, or axes that no power of
            # two divides at floors of an element or two (odd extents on a
            # small grid): CTAs of one to 16 threads are no layout to start
            # a search from.  The kernel stays without a seed.
            return []
        if (
            spec.search_surface.min_search_threads(spec, inner) > 1
            and blocks[inner] == fragments[inner].default()
            and threads[inner]
            == max(blocks[inner], spec.block_sizes.block_id_lookup(inner).min_size)
        ):
            # An axis whose thread counts the search floors at a warp, a
            # 1-D pointwise nest of more than a warp
            # (``floor_single_axis_pointwise_warp_search``), starts at a
            # block of a warp or more, which is its default block too.  A
            # layout that is that block with a thread to each of its
            # elements is what the automatic count launches there: the code
            # of the default config, and no seed (an odd extent whose block
            # the kernel does not bound above two warps).  The threads are
            # held against the block a config has, which a registered
            # minimum above the axis raises.  Any other layout of such a
            # nest has one or two warps on the axis, counts that search
            # takes.
            return []
        # What a thread walks of the other axes, at their floors: lowered
        # until it and what the thread holds of the stride-1 axis are a run
        # (a run of packets leaves one element of each, where the kernel
        # compiles with a block that small).  The largest first, of equals
        # the outermost in memory.
        outer = nest.order[:-1]
        least = {
            block_id: max(
                threads[block_id], spec.block_sizes.block_id_lookup(block_id).min_size
            )
            for block_id in outer
        }
        # What the thread holds of the stride-1 axis: the axis where one run
        # covers it, a run's step of it otherwise, and no more than its block
        # (a block the kernel bounds below a run is all a thread has).
        held = min(extents[inner] if one_thread else step, blocks[inner])
        while held * math.prod(blocks[b] // threads[b] for b in outer) > run and (
            walked := [b for b in outer if blocks[b] > least[b]]
        ):
            blocks[max(walked, key=lambda block_id: blocks[block_id])] //= 2
        if math.prod(cdiv(extents[b], blocks[b]) for b in ids) > cls.GRID_CTAS:
            # More CTAs than a launch takes: the walked blocks are below the
            # floors that bound the grids of the search's own configs.
            return []
        seed: dict[str, object] = {
            "block_sizes": _seq_config_list(spec.block_sizes, blocks),
            "num_threads": _seq_config_list(spec.num_threads, threads),
        }
        if nest.packet > 1:
            seed["cute_vector_widths"] = _seq_config_list(
                spec.cute_vector_widths, {inner: nest.packet}
            )
        if len(ids) > 1:
            # The digits of the grid and of the thread index, fastest first:
            # the thread axes beside the stride-1 axis, innermost first (a
            # warp runs along the first), then the axes a thread walks.  The
            # stride-1 axis is last, where its packets are the innermost
            # lane loop: a lane loop inside them renders them element by
            # element.
            walked = [
                block_id
                for block_id in reversed(nest.order[:-1])
                if block_id not in thread_axes
            ]
            order = [b for b in thread_axes if b != inner] + walked + [inner]
            axes = list(spec.loop_orders[0].block_ids)
            seed["loop_orders"] = [[axes.index(block_id) for block_id in order]]
        return [Config.from_dict(seed)]
