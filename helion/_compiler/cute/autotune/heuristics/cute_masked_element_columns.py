from __future__ import annotations

from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import torch
from torch.fx import Node

from .....language.memory_ops import load
from .....language.memory_ops import store
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....variable_origin import BlockSizeOrigin
from ..search_surface import packet_tile_storage_order
from .cute import _cute_static_block_extent
from .cute import _seq_config_list
from .cute_nest_storage import lanes_may_reorder

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


class _Columns(NamedTuple):
    """The tiles of the seed: the stride-1 axis and the next storage axis
    with their threads, the outermost axis with its lanes, the size of every
    tile and the tiles in the seed's loop order."""

    row: int
    row_threads: int
    fill: int
    fill_threads: int
    column: int
    lanes: int
    sizes: dict[int, int]
    order: tuple[int, ...]


def _beyond_the_facts(device_ir: DeviceIR, column: int) -> bool:
    """Whether the kernel's graphs hold what the layout was not measured
    with and the conditions on its ``memory_op_facts`` do not exclude,
    ``column`` being the block of the column's tile:

    - a load or a store of a kernel tensor (an argument, or a tensor the
      kernel allocates) with a ``None`` among its subscripts
      (``weights[None, tile_k]``, ``copy[None, tile_b, tile_q, tile_k]``).
      The ``None`` takes a position of the index and no dim of the tensor,
      and the fact has an entry for each subscript that indexes a dim
      (``utils.fact_subscripts``), so the facts say what the access does;
      no kernel with one was rendered or measured with the layout, whose
      gate was drawn while the facts behind a ``None`` were a dim off.  A
      subscripted
      ``tile.index`` is a load too (``tile_h.index[:, None, None]``, in the
      measured kernels) and no kernel tensor: its fact names no tile with
      the ``None`` or without;
    - a load under an ``extra_mask`` with a dim that the column's tile
      sizes, as the tile's own size or in an expression of it (the mask of
      ``hl.arange(2 * tile_b.block_size)``): the mask holds a value per
      lane of the column, or several.  A fact gives the length of the
      loaded tensor and not what masks the load, and a load at a computed
      coordinate of the column (``table[2 * tile_b.index]``) reads a tensor
      of any length under the mask it is given.
    """
    host_function = device_ir.host_function
    assert host_function is not None
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.op != "call_function" or node.target not in (load, store):
                continue
            accessed = node.args[0]
            tensor = accessed.meta.get("val") if isinstance(accessed, Node) else None
            if (
                isinstance(tensor, torch.Tensor)
                and tensor in host_function.tensor_to_origin
                and any(
                    subscript is None
                    for subscript in cast("list[object]", node.args[1])
                )
            ):
                return True
            mask = node.args[2] if node.target is load and len(node.args) > 2 else None
            value = mask.meta.get("val") if isinstance(mask, Node) else None
            if not isinstance(value, torch.Tensor):
                continue
            for size in value.shape:
                if not isinstance(size, torch.SymInt):
                    continue
                for symbol in size._sympy_().free_symbols:
                    found = host_function.expr_to_origin.get(symbol)
                    if (
                        found is not None
                        and isinstance(found.origin, BlockSizeOrigin)
                        and found.origin.block_id == column
                    ):
                        return True
    return False


class CuteMaskedElementColumnsHeuristic(AutotunerHeuristic):
    """Seed one element per thread where the stride-1 axis takes no packet,
    with the thread's work a column of the outermost axis, loads first.

    A pointwise kernel that tiles a padded output and loads the tensors it
    pads (``out[tile_b, tile_h, tile_q, tile_k]`` over ``Q + pad`` by
    ``K + pad``, every load under an ``extra_mask`` of its window) reads
    tensors that are shorter than the tile's stride-1 axis.  A lane's load
    there is a packet only where its mask is one value over the packet,
    which a window whose length no packet divides rules out (49 bf16 of 56:
    the last packet is half inside).  The pointwise seeds size their tiles
    by that packet all the same, so each of their threads runs its vector
    lanes as scalar loads behind their own masks, one after the other: a
    lane's load issues after the lane before it has computed, and the
    thread has one load in flight.

    Here every thread takes one element of the stride-1 axis and of the
    next storage axis, so a load's mask along them is one value for the
    thread, and a warp of ``WARP_THREADS`` reads whole runs of the stride-1
    axis: the largest power of two that divides it, the next axis filling
    the warp (8 by 4 of 56 by 56; no thread is masked off by the tiles).
    The thread's work is a column of ``LANES`` elements of the outermost
    storage axis, a lane loop whose loads ``cute_lane_unroll`` issues
    ``LANE_UNROLL`` at a time before the first of them computes, and which
    leaves the loads that do not index that axis outside it (a position
    index and the bias gathered through it load once per thread).  The
    other axes keep a tile of one, and so does the next axis where the
    stride-1 run is a whole warp.  The loop order is the axes with threads,
    the stride-1 one first, then the column axis, then the tiles of one.

    Measured on B200 on the two kernels of the better-benchmark corpus with
    this structure, Swin's padded window softmax over ``[512, 16, 56, 56]``
    bf16 with a shift mask (amax_sum_ac4bab3e35d2) and without one
    (amax_sum_821fb95bd167), as kernel time over that of the config a full
    search chose, each kernel's configs interleaved in one process, in that
    order.  The full search's configs set evict-last on the loads of three
    and two small inputs, which a timer that flushes L2 before every call
    rewards, and read 1.29 and 1.04 without them; no config below names a
    load policy:

    - this seed 0.975 and 0.968, where the fastest of the other compiler
      seeds without a load policy (one 16-byte lane a thread under
      ``cute_guarded_lanes``) read 2.8 and 2.6.  On the second kernel the
      seed reads differently from process to process: about 37 us in four
      (this one and the three searches at 10 configs below) and 40 to 41 us
      in five others (the three searches at 100 configs and the two
      comparisons of the searches), where the full search's config read
      38.1 to 39.0, so between 0.97 and 1.05 of it;
    - at 16 lanes 1.19 and 1.13, at 64 lanes 0.99 and 0.99, at 128 lanes
      1.02 and 1.02; with the lanes unrolled four at a time 7% more, 16 at
      a time the same; two warps a CTA 2 and 5% more, a run of 16 by two
      rows (two of 16 threads masked off) 11 and 7% more;
    - which part carries it, at 16 lanes and the reversed storage order
      (1.37 and 1.31): the lanes not unrolled 2.05 and 2.13; a thread per
      element of the column axis instead of lanes, 512 threads a CTA, 2.71
      and 2.76; eight lanes a thread along the stride-1 axis, the other
      seeds' layout, 2.74 and 2.63;
    - the loop order: the column axis as the slowest grid axis (the
      reversed storage order) 1.17 and 1.11 at 32 lanes, and at 16 lanes
      the stride-1 axis as the slowest (the source order) 2.28 and 2.42,
      where the CTAs that share a row's lines launch a whole pass of the
      grid apart.  Four orders with the tile-of-one axis slowest read
      within 4% of each other;
    - ``l2_last`` on every load changes nothing at this layout (0.967 and
      0.971): the seed names no load policy.

    ``HeuristicSearch`` on those two kernels, as the time of its choice
    over that of the full search's, both read in one process, without the
    seed and with it: 2.21 to 0.98 and 1.93 to 1.05 at 10 timed configs,
    1.80 to 0.96 and 1.63 to 1.02 at 100 (two more pairs of searches with
    it: 0.97 and 1.05, then 0.97 and 1.05; 0.98 and 1.05, then 0.96 and
    1.04).  All twelve searches with the seed kept its tiles, threads and
    loop order.  They ran while the gate below had earlier forms, which
    differed at other shapes and structures: on the two kernels those forms
    gave the seed lists and the search space that this gate gave on the
    ``main`` of that time.  Both have grown since, by seeds of families
    that landed later and by the search fields ``cute_staged_load`` and
    ``cute_staged_store``, and no search was run with what was added.
    ``LANES``, ``LANE_UNROLL`` and the loop order were tuned on these two
    kernels, one source at one shape: the corpus holds no other kernel of
    this structure to check them on.

    The layout is for the structure that was measured (``_plan``):

    - a pointwise kernel of static shapes and one root grid whose tiles,
      three or more, are all of its grid and all laid out by its stores in
      one order (``packet_tile_storage_order``), the three tiles the layout
      sizes each of an extent the bind knows.  A kernel of dynamic shapes
      is bound for a range of sizes, and the lengths the conditions below
      read are then the size hints of the call that bound it; a tile whose
      bound is a tensor's value has no extent;
    - every load that reads the stride-1 tile reads it at its own stride-1
      position, from a tensor whose length along that axis is below the
      tile's and is no multiple of the ``PACKET_BYTES`` packet of its
      dtype.  A window that ends on a packet can load predicated packets,
      which this layout was not timed against.  Every load is held to the
      packet of its own dtype, which is narrower than the mechanism: the
      measured kernel's int64 position index takes packets of two, so an
      even window (50 of 56) gets no seed although its bf16 loads end
      inside a packet there too.  A load that gathers along the axis (a
      computed coordinate, or a strided dim of its tensor) was not helped
      enough: on an unpadded 3x3 stride-2 max pooling over
      ``[8192, 27, 27]`` bf16 (pointwise_eff4b8c521ae) this layout read
      1.24 of the full search's config, five of its 32 threads a row masked
      off, against 1.00 for a flattened tile of two scalar elements a
      thread with ``cute_guarded_lanes`` and ``cute_fmnmx_extrema``;
    - no load of a tensor shorter than the column axis through the
      column's tile (masked along the axis, or one row broadcast along
      it), and none under an ``extra_mask`` with a dim that the column's
      tile sizes (``_beyond_the_facts``): the column's lanes then load
      under no mask of their own.  A load at a computed coordinate of the
      axis is held to its mask alone: the first kernel reads its shift mask
      at ``tile_b.index % windows``, four windows for 512 batch elements,
      under the mask of the two inner axes;
    - no ``None`` among the subscripts of a load or a store of one of the
      kernel's tensors (``weights[None, tile_k]``), an access the layout
      was not rendered or measured with (``_beyond_the_facts``), and no
      load or store of a stack tensor (``hl.stacktensor_like``), whose
      fact names no dim of what it accesses;
    - every store into a tensor that the kernel's storage rule proves
      apart from the tensors it loads and from its other stores', and no
      other call kept for its effect (``cute_nest_storage.lanes_may_reorder``).
      A thread stores a block of ``LANE_UNROLL`` lanes of its column ahead
      of the next block's loads, where the program loads its tile before
      it stores it and finishes one store before the next
      (``KNOWN_GAPS.md``, cute-lane-loop-runs-accesses-lane-by-lane).
      The measured kernels store into a tensor they allocate;
    - a warp of threads that the extents of the two inner axes divide, in
      runs of the stride-1 axis that hold a packet of every masked load
      (eight bf16, the run that was measured; shorter runs, four of 60 or
      two of 62 elements, were not timed), and a column of at least
      ``LANE_UNROLL`` lanes that divides its axis.  The two kernels have
      four tiles and a warp of 8 by 4: a run of a whole warp and a kernel
      of three tiles follow the same rules untimed;
    - every tile within the range the search gives its axis, the tiles of
      one included: a long axis has a floor above one (four, for 64 heads
      in place of the measured 16), and several of its elements per CTA
      were not timed in this loop order.

    ``masked_element_columns_seed_configs`` plants the seed, after every
    other seed (``postprocess_seed_configs``) and named in
    ``ConfigSpec.autotuner_lead_seeds``, only beside a seed that already
    unrolls lanes.
    """

    name = "cute_masked_element_columns"
    backend = "cute"

    # Bytes of the packet the pointwise seeds size a lane by.
    PACKET_BYTES = 16
    WARP_THREADS = 32
    LANES = 32
    LANE_UNROLL = 8

    @classmethod
    def _plan(cls, env: CompileEnvironment, device_ir: DeviceIR) -> _Columns | None:
        spec = env.config_spec
        tiles = [item.block_id for item in spec.block_sizes]
        if (
            # A kernel of dynamic shapes is bound for a range of sizes: the
            # lengths of its loads below are the size hints of one call.
            not env.settings.static_shapes
            or not spec.pointwise_facts
            or len(tiles) < 3
            or len(spec.loop_orders) != 1
            or set(spec.loop_orders[0].block_ids) != set(tiles)
            or not set(tiles) <= set(spec.grid_block_ids)
            or not set(tiles) <= set(spec.num_threads.valid_block_ids())
            or not spec.supports_config_key("cute_lane_unroll")
            or (
                spec.kernel_grid_fact is not None
                and len(spec.kernel_grid_fact.roots) > 1
            )
        ):
            return None
        # The tiles from the stride-1 axis outward, as the stores lay them out.
        storage = next(
            (
                order
                for block_id in tiles
                if (order := packet_tile_storage_order(spec, tiles, block_id))
                is not None
            ),
            None,
        )
        if storage is None:
            return None
        row, fill, column = storage[0], storage[1], storage[-1]
        extents: dict[int, int] = {}
        for block_id in (row, fill, column):
            extent = _cute_static_block_extent(env, block_id)
            if extent is None:
                # A tile whose bound is a tensor's value has no size.
                return None
            extents[block_id] = extent
        # The elements of the longest packet a masked load would take.
        packet_run = 0
        for access in spec.memory_op_facts:
            if access.dtype is None:
                # A stack tensor's load or store: its fact names no dim.
                return None
            if access.kind != "load":
                continue
            for tile, affine, stride, extent in zip(
                access.subscript_block_ids,
                access.subscript_affine_block_ids,
                access.subscript_strides,
                access.subscript_extents,
                strict=True,
            ):
                if tile == column and extent < extents[column]:
                    # A tensor shorter than the column axis, through its tile.
                    return None
                if row not in (tile, affine):
                    continue
                if tile != row or stride != 1:
                    # A gather along the stride-1 axis: a computed coordinate
                    # (no tile of its own in the fact), or a strided dim of
                    # the tensor.
                    return None
                # One element for a 16-byte dtype, which every extent ends on.
                packet = cls.PACKET_BYTES // access.dtype.itemsize
                if extent >= extents[row] or extent % packet == 0:
                    # Unmasked along the axis, or masked where a packet ends.
                    return None
                packet_run = max(packet_run, packet)
        if not packet_run:
            return None
        row_threads = min(cls.WARP_THREADS, extents[row] & -extents[row])
        fill_threads = min(
            cls.WARP_THREADS // row_threads, extents[fill] & -extents[fill]
        )
        lanes = min(cls.LANES, extents[column] & -extents[column])
        if (
            row_threads < packet_run
            or row_threads * fill_threads != cls.WARP_THREADS
            or lanes < cls.LANE_UNROLL
        ):
            return None
        sizes = {
            **dict.fromkeys(tiles, 1),
            row: row_threads,
            fill: fill_threads,
            column: lanes,
        }
        for block_id, size in sizes.items():
            fragment = spec.block_sizes.block_id_lookup(block_id)._fragment(spec)
            if not fragment.low <= size <= fragment.high:
                # Also a tile of one on an axis whose floor the grid raised.
                return None
        if _beyond_the_facts(device_ir, column):
            # A mask along the column, or an access behind a new axis.
            return None
        if lanes_may_reorder(env, device_ir):
            # A block of lanes stores ahead of the next block's loads.
            return None
        # The axes with threads, the column axis, then the tiles of one.
        order = [row, fill, column] if fill_threads > 1 else [row, column]
        order += [block_id for block_id in storage if block_id not in order]
        return _Columns(
            row, row_threads, fill, fill_threads, column, lanes, sizes, tuple(order)
        )

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls._plan(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        plan = cls._plan(env, device_ir)
        if plan is None:
            return []
        spec = env.config_spec
        threads = {plan.row: plan.row_threads, plan.fill: plan.fill_threads}
        ids = list(spec.loop_orders[0].block_ids)
        return [
            Config.from_dict(
                {
                    "block_sizes": _seq_config_list(spec.block_sizes, plan.sizes),
                    # One thread walks the column: its elements are lanes.
                    "num_threads": _seq_config_list(
                        spec.num_threads, {**threads, plan.column: 1}
                    ),
                    "cute_vector_widths": _seq_config_list(spec.cute_vector_widths, {}),
                    "loop_orders": [[ids.index(block_id) for block_id in plan.order]],
                    "cute_lane_unroll": cls.LANE_UNROLL,
                }
            )
        ]


def masked_element_columns_seed_configs(
    env: CompileEnvironment, device_ir: DeviceIR, configs: Sequence[Config]
) -> list[Config]:
    """``CuteMaskedElementColumnsHeuristic``'s seed for a kernel whose other
    seeds are ``configs``, where one of them unrolls lanes.

    The search varies ``cute_lane_unroll`` on a kernel one of whose seeds
    sets it (``cute_flat_fields``), and this seed's layout reads the
    extents: planted on its own it would open the knob at the shapes it fits
    and at no other shape of the kernel, where ``autotune_multi`` needs one
    search space (``structural_fingerprint``) over the shapes it tunes.
    Beside a seed that unrolls lanes the knob is open without this one, so
    the seed leaves every kernel's search space as it is.  The measured
    kernels have such a seed, the pointwise family's with several rows a
    thread (``CutePointwiseVecHeuristic``), for the operands that do not
    index the batch.

    A load under an ``extra_mask`` opens the knob as well, at every shape
    of a pointwise kernel (``search_surface.pointwise_guarded_lane_sites``),
    and the measured kernels mask their loads: there the seed would open
    nothing on its own either, and it is planted as it was measured, beside
    the other seed.  The layout's conditions read the lengths of the loaded
    tensors and ask for no mask, so the rule still decides the search space
    of a kernel that meets them without one."""
    if not any(
        cast("int", seed.config.get("cute_lane_unroll", 1)) > 1 for seed in configs
    ):
        return []
    return CuteMaskedElementColumnsHeuristic.get_seed_configs(env, device_ir)
