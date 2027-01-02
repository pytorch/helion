from __future__ import annotations

import dataclasses
import itertools
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
from typing import cast

import torch

from .....autotuner.config_fragment import EnumFragment
from .....exc import InvalidConfig
from .....language.atomic_ops import atomic_add as language_atomic_add
from .....language.atomic_ops import atomic_extra_mask
from .....language.atomic_ops import plain_relaxed_atomic_add
from .....language.memory_ops import load as language_load
from .....language.memory_ops import store as language_store
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....utils import dim_subscripts
from ... import target_facts
from ...cache_policy_loads import CachePolicy
from ...cutedsl_compat import readonly_packet_load_supported
from ...emitters.lane_packets import _CUTE_VECTOR_UNROLL_DTYPES
from ...flat_gather_lane import base_aligned_for_seed
from ...paged_attention_registers import launch_registers
from ...persistent_branch_vec import _DTYPE_INFO
from ...reduction_lanes import WARP_THREADS
from ...reduction_lanes import fits_row_packets
from ...reduction_lanes import unrolled_masked_row_lanes
from ...thread_budget import MAX_THREADS_PER_BLOCK
from ..search_surface import cute_lane_carry_row
from .cute import _cute_static_block_extent
from .cute import _device_l2_bytes
from .cute import _seq_config_list
from .cute_launch_bounds import keeps_default
from .cute_nest_storage import accessed_place
from .cute_nest_storage import block_dims
from .cute_nest_storage import host_calls
from .cute_nest_storage import host_tensor_accesses
from .cute_nest_storage import inputs
from .cute_nest_storage import proven_apart
from .cute_nest_storage import reduces
from .cute_nest_storage import row_dims
from .cute_nest_storage import stores_where_loaded
from .cute_nest_storage import tensors_lie_as_traced
from .cute_resident_reductions import _with_host_sums
from .cute_row_folds import same_rows_in_any_tile
from .cute_row_stream_retention import _stream_bytes
from .cute_row_stream_retention import row_streams

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Sequence

    import sympy

    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR

# The ``helion.language`` modules whose operations a seeded nest may hold:
# tracing plumbing, loads and stores, views, tile coordinates and the
# carries' initializers.  Anything else (an atomic, ``hl.reduce``, a scan, a
# barrier, inline assembly) is one of the things the lowering declines.
_PLAIN_LANGUAGE_MODULES = frozenset(
    {
        "helion.language._tracing_ops",
        "helion.language.memory_ops",
        "helion.language.view_ops",
        "helion.language.tile_ops",
        "helion.language.creation_ops",
    }
)


@dataclasses.dataclass(frozen=True)
class _CarryRowPlan:
    # The grid tile's block and the device loop's.
    grid_block_id: int
    loop_block_id: int
    reduction_block_id: int
    # The row's length and its ``(threads, vec)`` layouts, widest vector first.
    size: int
    layouts: tuple[tuple[int, int], ...]
    # Whether the layouts share a warp among several splits.
    short: bool
    # The rows a thread may walk per trip of the device loop
    # (``lane_loops/tile_trips.py``), most first; empty where the tile's
    # reductions feed more than the carried values or for warp-rounded layouts.
    trips: tuple[int, ...]
    # The threads a row may have there (``_trip_threads``).
    trip_threads: frozenset[int]
    # Whether the loop stores a reduction of each row in one element.
    stores_row_sums: bool
    # Whether the planted layouts need ``cute_unpadded_rows=True`` (exact
    # whole-warp non-power-of-two rows; false for power-of-two and warp-rounded
    # masked layouts).
    unpadded: bool


def _nest_facts(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    loop_block_id: int,
    row_block_id: int,
    row_size: int,
) -> bool | None:
    """What the device IR shows of the conditions under which the lanes of
    a vector row carry their values through the device loop in one nest
    (``lane_loops/split.py``, ``_lane_carry_nest``): ``None`` where the
    lowering declines, else whether the tile's own reductions feed nothing
    but the carried values (what running several rows per trip takes,
    ``lane_loops/tile_trips.py``).

    * The kernel is a grid tile around one device loop over
      ``loop_block_id`` and nothing else: no branch, no further loop.
    * Its operations are plain ones (``_PLAIN_LANGUAGE_MODULES``), plus
      relaxed void ``hl.atomic_add`` statements inside the device loop.
    * The loop carries values (which may read a row reduction) and stores
      (via ``hl.store`` or relaxed void ``hl.atomic_add``) something computed
      from a reduction along the row.
    * Every tensor it loads is proven apart from every one it stores, and
      so are the tensors of two stores of the loop and of one of the loop
      and one after it, by the storage rule the lowering applies
      (``cute_nest_storage.proven_apart``).

    The lowering still proves each config (the affine store addresses, the
    scalars private to a lane); a nest these facts admit and it declines
    costs the search one compile per seed.
    """
    from ....device_ir import ForLoopGraphInfo
    from ....device_ir import RootGraphInfo

    roots = [info for info in device_ir.graphs if isinstance(info, RootGraphInfo)]
    loops = [info for info in device_ir.graphs if isinstance(info, ForLoopGraphInfo)]
    if (
        len(roots) != 1
        or len(loops) != 1
        or len(device_ir.graphs) != 2
        or list(loops[0].block_ids) != [loop_block_id]
    ):
        return None
    row = env.block_sizes[row_block_id].symbol()
    tile = env.block_sizes[loop_block_id].symbol()
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            module = getattr(node.target, "__module__", "") or ""
            if node.op == "call_function" and module.startswith("helion.language"):
                if (
                    plain_relaxed_atomic_add(node)
                    and info is loops[0]
                    and not node.users
                ):
                    continue
                if module not in _PLAIN_LANGUAGE_MODULES or (
                    module == "helion.language.memory_ops"
                    and node.target not in (language_load, language_store)
                ):
                    return None
    accesses = host_tensor_accesses(device_ir, include_atomics=True)
    if accesses is None:
        return None
    loop_stores = accesses.stored(loops[0].graph_id)
    later_stores = accesses.stored(roots[0].graph_id)
    apart = proven_apart(env, device_ir, accesses.tensors)
    if apart is None or not all(
        frozenset(pair) in apart
        for pair in (
            *itertools.product(accesses.loaded, {*loop_stores, *later_stores}),
            *itertools.combinations(loop_stores, 2),
            *itertools.product(loop_stores, later_stores),
        )
    ):
        return None
    nodes = list(loops[0].graph.nodes)
    reductions = {node for node in nodes if reduces(node, row, row_size)}
    folds = {node for node in nodes if reduces(node, tile, None)}
    carried = [
        value
        for node in nodes
        if node.op == "output"
        for value in cast("list[object]", node.args[0])
        if isinstance(value, torch.fx.Node)
    ]
    stores = [
        node for node in nodes if node.target in (language_store, language_atomic_add)
    ]
    if not carried or not any(inputs(node) & reductions for node in stores):
        return None
    return not any(inputs(node) & folds for node in stores)


def _sums_behind(device_ir: DeviceIR, row: sympy.Expr, size: int) -> bool:
    """Whether the kernel reduces something along the row outside its device loop."""
    from ....device_ir import RootGraphInfo

    return any(
        reduces(node, row, size)
        for info in device_ir.graphs
        if isinstance(info, RootGraphInfo)
        for node in info.graph.nodes
    )


def _loop_writes(device_ir: DeviceIR) -> list[torch.fx.Node]:
    """The stores and atomic updates of the device loop."""
    from ....device_ir import ForLoopGraphInfo

    return [
        node
        for info in device_ir.graphs
        if isinstance(info, ForLoopGraphInfo)
        for node in info.graph.nodes
        if node.target in (language_store, language_atomic_add)
    ]


def _trip_threads(
    device_ir: DeviceIR,
    layouts: tuple[tuple[int, int], ...],
    splits: int | None,
    row: sympy.Expr,
    size: int,
) -> frozenset[int]:
    """The threads, of ``layouts``, for which a short row gets seeds with several rows a trip.
    These run as a serial loop, which takes no branch, and some writes bring one:

    * One with a mask (``hl.store(..., extra_mask=)``).
    * An atomic update of one element, which one of the row's threads makes.
    * An atomic update, or a store of one element, with the check of its bounds ahead of
      it.  Both have that check where the row shares its warp with other splits and the last
      tile of the ``splits`` is not full, the store also with an index tensor::

          if indices_0 < 300:
              (out.iterator + ...).store(sum_1)

    A store along the row has none where it goes in packets, which take the check as an
    argument.  Whether it does is left to the lowering, at one compile per seed.  (Where a
    row sum reads a row that is loaded ahead of the loop, the kernel is one block of 128
    threads, and any write would do.)"""

    def takes(node: torch.fx.Node, threads: int) -> bool:
        atomic = node.target is language_atomic_add
        along_row = bool(row_dims(node, row, size))
        if (atomic_extra_mask(node.args) if atomic else node.args[3]) is not None:
            return False
        if along_row and not atomic:
            return True
        shared = max(1, WARP_THREADS // threads)
        if shared > 1 and (splits is None or splits % shared):
            return False
        if atomic:
            return along_row or threads == 1
        return not any(isinstance(at, torch.Tensor) for at in accessed_place(node)[1])

    writes = _loop_writes(device_ir)
    return frozenset(
        threads
        for threads, _vec in layouts
        if all(takes(node, threads) for node in writes)
    )


def unsearched_row_defaults(
    env: CompileEnvironment, device_ir: DeviceIR
) -> list[Config]:
    """What a kernel runs without a search if it reduces rows inside a device loop: the
    first of these configs that renders. They are its first seed that asks for more than one
    thread for a row, and a block of one row. An example is the backward of a LayerNorm::

        for tile_y in hl.tile(1024):
            part0 = hl.zeros([tile_y, 768])
            for tile_x in hl.tile(128):
                row = in0[tile_y, tile_x, :].to(torch.float32)
                out0[tile_y, tile_x, :] = row - torch.sum(row, -1, keepdim=True)
                part0 = part0 + torch.sum(row, 1)
            ws[tile_y, :] = part0

    A block of the default config has 32 splits with 32 rows each, [32, 32] above, and a
    thread for each row, which walks its columns one by one. With the first such seed the
    131072 rows above took 148 us instead of 9154 (bf16, GB300). Other seeds have one thread
    for a row, too: beside an atomic add one of them has 64 splits with 32 rows.

    Another seed beside an atomic add has a thread add up its adds first
    (``cute_atomic_add_slots``). That pays where the same rows of the table come up often. A
    block of one row takes its place: 195 us and not 324 for 2250 splits of 128 rows with 97
    columns at random indices (fp32, H100). It does so in a table of few rows, too, where it
    is slower: 499 us and not 227 for one of 8 rows (GB300). Adds to a bf16 table do not get
    that block, as said below, and keep the seed: 502 us for the same rows on the H100, and
    1530 with the default. (Beside one of fp16 there is no such seed.)

    Some of these kernels have no such seed, as with an atomic add and rows of an odd number
    of columns, or no code with it. They get the block of one row: for 288000 rows of 97
    columns and an add in fp32 that took 173 us instead of 1931.

    The default config stays for

    - a kernel whose values depend on the tile (``same_rows_in_any_tile``),
    - a loop that writes or carries nothing for each column, as one with ``norm[tile_y,
      tile_x] = torch.sum(row, -1)`` alone. A thread of the default only adds up its row
      there, and more threads for a row ran at down to 0.37x,
    - few splits, or few rows in each. A block of the default has up to 1024 threads and 32
      rows of 32 splits. With 8 splits each row has 4 threads, and the block works on all
      rows at once: 8 splits of 128 rows with 40 columns took 18 us, and 69 us with the
      first seed, which has a block of 32 to 64 threads for a row of each split. The limit
      is 512 rows, counting up to 32 splits with up to 32 rows each,
    - exactly 512 such rows of 33 to 48 or 65 to 72 columns. With a thread for each column
      a quarter or more of two or three warps is idle, and the default has two threads for a
      row there, not one as with more rows. Loops over 8192 to 30000 splits of 16 rows with
      33 columns took up to 1.18 times as long,
    - rows of fewer than 32 columns, which do not fill a warp: 16 splits of 65536 rows with
      4 columns took 2.6 times as long with the first seed,
    - few splits of short rows, with fewer than 1024 columns in one row of each split. The
      first seed has no more threads at work than that, and a block of the default has 1024:
      16 splits of 128 rows with 33 columns took 57 us, and 70 us with the first seed,
    - values in fp64 on a device that has few units for it. To add up a row across a warp
      takes five more operations of each thread, and a warp computes 32 columns at once even
      where a row has one left. Beside a carried sum the maxima of 4096 splits of 16 rows
      with 33 columns took 116 us and not 18,
    - rows accessed by an index tensor along the columns, or by a slice whose columns are not
      next to each other in memory. A block of one row loads lines of which it needs
      only a part. In a transposed table each of its columns lies in another line, and a
      warp of the default config reads 32 neighboring rows from one. From 4096 splits on
      some of these loops took up to 1.4 times as long. In a histogram the adds of the
      columns wait for each other: 1024 splits of 33 rows with 48 columns took 0.94 ms and
      not 0.62,
    - rows without such a seed that are added in 16 bits. Each element takes a loop of
      compare-and-swap on the 32 bits that it shares with its neighbor, and a block of one
      row adds all columns at once: the rows of 97 columns above took 118 ms instead of 79
      where their indices repeat as in a Zipf distribution."""
    spec = env.config_spec
    blocks = cute_lane_carry_row(spec)
    host = device_ir.host_function
    if blocks is None or host is None or keeps_default(env):
        return []
    tiles, row = blocks
    splits, *_, rows = (_cute_static_block_extent(env, tile) or 0 for tile in tiles)
    columns = spec.cute_static_reduction_extents.get(row, 0)
    block_rows = min(splits, 32) * min(rows, 32)
    # One for each column, in whole warps.
    row_threads = -(-columns // WARP_THREADS) * WARP_THREADS
    if (
        block_rows < 512
        or (block_rows == 512 and 4 * (row_threads - columns) >= row_threads)
        or columns < WARP_THREADS
        or splits * columns < MAX_THREADS_PER_BLOCK
        # (Ahead of what reads the places of the accesses: it refuses stacked tensors.)
        or not same_rows_in_any_tile(env, device_ir, host)
        or not _keeps_a_row(env, device_ir, row)
        or _rows_lie_apart(env, device_ir, row)
        or (_computes_in_fp64(device_ir) and target_facts.fp64_is_slow(env.device))
    ):
        return []
    takes_one_row = not _adds_halves_of_words(device_ir)
    seeds = (
        seed
        for seed in map(spec.promoted_config, spec.compiler_seed_configs)
        if spec.num_threads.config_get(seed.num_threads, row, 0) > 1
        and not (takes_one_row and seed.cute_atomic_add_slots)
    )
    configs = [*itertools.islice(seeds, 1)]
    if takes_one_row:
        one_row = Config(block_sizes=[1] * len(spec.block_sizes))
        configs.append(spec.promoted_config(one_row))
    return configs


def _keeps_a_row(env: CompileEnvironment, device_ir: DeviceIR, row: int) -> bool:
    """Whether the device loop writes something along the row, or carries it."""
    from ....device_ir import ForLoopGraphInfo

    symbol = env.block_sizes[row].symbol()
    size = _cute_static_block_extent(env, row)
    assert size is not None
    carried = (
        value
        for info in device_ir.graphs
        if isinstance(info, ForLoopGraphInfo)
        for output in info.graph.find_nodes(op="output")
        for value in cast("Sequence[object]", output.args[0] or ())
        if isinstance(value, torch.fx.Node)
    )
    return any(
        row_dims(write, symbol, size) for write in _loop_writes(device_ir)
    ) or any(block_dims(value.meta["val"], symbol, size) for value in carried)


def _computes_in_fp64(device_ir: DeviceIR) -> bool:
    """Whether the kernel has any value in fp64."""
    return any(
        getattr(node.meta.get("val"), "dtype", None) == torch.float64
        for info in device_ir.graphs
        for node in info.graph.nodes
    )


def _rows_lie_apart(env: CompileEnvironment, device_ir: DeviceIR, row: int) -> bool:
    """Whether the kernel accesses a row by an index tensor along its columns, or by a slice
    whose columns are not next to each other in memory, like ``x[tile_y, tile_x, ::2]`` or a
    row of a transposed table."""
    symbol = env.block_sizes[row].symbol()
    size = _cute_static_block_extent(env, row)
    assert size is not None
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.target not in (language_load, language_store, language_atomic_add):
                continue
            tensor, index = accessed_place(node)
            along = row_dims(node, symbol, size)
            if any(
                not isinstance(at, slice) or tensor.stride(dim) * (at.step or 1) != 1
                for dim, at in dim_subscripts(tensor.ndim, index)
                if dim in along
            ):
                return True
    return False


def _adds_halves_of_words(device_ir: DeviceIR) -> bool:
    """Whether the kernel has an atomic add to a tensor of fewer than 32 bits."""
    return any(
        node.target is language_atomic_add
        and accessed_place(node)[0].dtype.itemsize < torch.float32.itemsize
        for info in device_ir.graphs
        for node in info.graph.nodes
    )


class CuteLaneCarryRowHeuristic(AutotunerHeuristic):
    """Seed the vector row of a persistent row reduction inside a
    device loop under a grid tile: a mix-order reduction, whose rows are
    reduced over their columns while per-column partials are carried over a
    split's rows (a LayerNorm backward).

    One thread owns V consecutive columns (one packet per operand). When
    ``row_len / V`` fills whole warps, both tile axes run on one thread.
    Shorter rows can share a warp across independent grid splits. In both
    cases the lanes carry their partials through the row loop in
    one nest (``lane_loops/split.py``, ``_lane_carry_nest``): each row's
    packets are loaded once, where the scalar lanes the search reaches
    otherwise walk the rows twice.  The layouts are V = 8, 4 and 2 where one
    packet holds V of the row's widest elements and the row takes at most
    ``MAX_THREADS``: 96 x 8, 192 x 4 and 384 x 2 for 768 columns, 256 x 8
    and 512 x 4 for 2048.  Which one wins depends on what the rows feed (a
    row whose sums are only stored ran fastest on the most threads, one that
    rewrites every element on the widest packets), so each is planted.  A
    row whose length is not a power of two runs unpadded
    (``cute_unpadded_rows``), as the lone row of
    ``CutePersistentUnpaddedRowsHeuristic`` does. Where no whole warps of
    vectors tile the row exactly, power-of-two rows use one subgroup per
    split and several splits per warp, and layouts that give a whole CTA to
    the rows of one split (``_long_split_seeds``), where
    ``tensors_lie_as_traced``. Other rows (for example, 144 = 18 * 8)
    fall back to warp-rounded ``trip=1`` masked layouts (such as 32 x 8,
    64 x 4, and 96 x 2 for 144) with active-element masks on the trailing
    threads.

    Behind the one-row seeds come the same layouts at several rows per trip
    of the device loop: its tile of ``U`` rows on the one thread, a lane
    loop of rows (``lane_loops/tile_trips.py``), with ``cute_lane_unroll``
    issuing the loads of a trip's rows ahead of the first row's reductions.
    A small grid leaves few warps per SM, and a row's loads then wait behind
    the previous row's barriers: four rows per trip ran a 512-CTA LayerNorm
    backward 15% faster than one.  ``U`` is 4 and 2 where it divides the
    loop's static extent (exact layouts only, including subwarps).

    The seeds are planted where the device IR shows what the lowering
    proves (``_nest_facts``): carried partials may also read a finalized row
    reduction (updating in the consume pass), while nests that update a tensor
    in place or whose output may alias an input get none.
    """

    name = "cute_lane_carry_row"
    backend = "cute"
    priority = 103
    VECTORS = (8, 4, 2)
    TRIPS = (4, 2)
    # The most threads a planted row takes, 16 warps.  The layout at the
    # cap was already behind the wider packets where both were timed (2048
    # columns: 512 x 4 was 12% behind 256 x 8), so none beyond it is planted.
    MAX_THREADS = 16 * WARP_THREADS

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> _CarryRowPlan | None:
        spec = env.config_spec
        blocks = cute_lane_carry_row(spec)
        if (
            blocks is None
            or len(blocks[0]) != 2
            or any(item.min_size > 1 for item in spec.block_sizes)
        ):
            return None
        (grid_block_id, loop_block_id), reduction_block_id = blocks
        loop = spec.block_sizes.block_id_lookup(loop_block_id)
        rows = _cute_static_block_extent(env, loop_block_id)
        size = spec.cute_static_reduction_extents[reduction_block_id]
        row = env.block_sizes[reduction_block_id].symbol()
        non_pow2 = size & (size - 1) != 0
        itemsize = spec.cute_row_itemsizes.get(reduction_block_id)
        maximum = min(cls.MAX_THREADS, cast("int", spec.max_reduction_threads))
        exact_layouts = tuple(
            (size // vec, vec)
            for vec in cls.VECTORS
            if size % vec == 0
            and (size // vec) % WARP_THREADS == 0
            and size // vec <= maximum
            and fits_row_packets(itemsize, vec, spec.target_device_capability)
        )
        if exact_layouts:
            if non_pow2 and not spec.supports_config_key("cute_unpadded_rows"):
                return None
            layouts = exact_layouts
        elif not non_pow2:
            # No whole warp of packets fits. Rather than one scalar load per
            # thread of a 32-column row, try several splits per warp, e.g.:
            #   block=(8, 4, 1)
            #   for row in range(...):
            #       packet = ...  # four adjacent columns of this split
            #       total = cute.arch.warp_reduction_sum(partial, threads_in_group=8)
            # A subgroup owns its columns for the entire loop. Putting those
            # four threads on the loop axis instead would need to combine
            # their four partials of each column on every trip.  A row of one
            # packet has one thread, and the warp 32 splits: block=(32, 1, 1).
            # Their packets rest on where each tensor starts, also a view of an argument:
            # ``x.as_strided(size, stride, 5)`` starts at another element where ``x``
            # itself is a view. Keep only placements the wrapper proves.
            accesses = host_tensor_accesses(device_ir, include_atomics=True)
            if (
                # Several splits share a warp, so the lowering has to know where each store
                # goes.  The rows are those of a loop over a dim of its own, not of the grid
                # tile (``hl.tile(tile.begin, tile.end)``), the code holds their number, and
                # no index is loaded (``out[ids[tile_s, tile_r]]``).
                rows is None
                or stores_where_loaded(device_ir)
                # Nor has it a layout for a sum over the partials behind the loop.
                or _sums_behind(device_ir, row, size)
                or accesses is None
                or not tensors_lie_as_traced(env, device_ir, accesses)
                or host_calls(device_ir, frozenset({"as_strided"}))
            ):
                return None
            grid = spec.block_sizes.block_id_lookup(grid_block_id)
            layouts = tuple(
                (threads, vec)
                for vec in cls.VECTORS
                if 1 <= (threads := size // vec) < WARP_THREADS
                and threads <= maximum
                and WARP_THREADS // threads <= grid.max_size
                and fits_row_packets(itemsize, vec, spec.target_device_capability)
            )
        else:
            rounded: list[tuple[int, int]] = []
            for vec in cls.VECTORS:
                if size % vec != 0:
                    continue
                threads = (
                    (size // vec + WARP_THREADS - 1) // WARP_THREADS
                ) * WARP_THREADS
                if (
                    threads <= maximum
                    and fits_row_packets(itemsize, vec, spec.target_device_capability)
                    and unrolled_masked_row_lanes(size, threads, vec) is not None
                ):
                    rounded.append((threads, vec))
            layouts = tuple(rounded)
        short = not exact_layouts and not non_pow2
        if not layouts:
            return None
        folds_feed_carries = _nest_facts(
            env, device_ir, loop_block_id, reduction_block_id, size
        )
        if folds_feed_carries is None:
            return None
        splits = _cute_static_block_extent(env, grid_block_id)
        trip_threads = (
            _trip_threads(device_ir, layouts, splits, row, size)
            if short
            else frozenset(threads for threads, _vec in layouts)
        )
        trips = (
            ()
            if (non_pow2 and not exact_layouts) or not trip_threads
            else tuple(
                trip
                for trip in cls.TRIPS
                if folds_feed_carries
                and rows is not None
                and rows % trip == 0
                and loop.max_size >= trip
                and spec.supports_config_key("cute_lane_unroll")
            )
        )
        return _CarryRowPlan(
            grid_block_id,
            loop_block_id,
            reduction_block_id,
            size,
            layouts,
            short,
            trips,
            trip_threads,
            stores_row_sums=any(
                write.target is language_store
                and not row_dims(write, row, size)
                and any(reduces(node, row, size) for node in inputs(write))
                for write in _loop_writes(device_ir)
            ),
            unpadded=bool(exact_layouts) and non_pow2,
        )

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        plan = cls._plan(env, device_ir)
        return plan is not None and not plan.short

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        plan = cls._plan(env, device_ir)
        return None if plan is None or plan.short else cls._row_seeds(env, plan)

    @classmethod
    def short_row_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        """The seeds of rows that share a warp, the first with each form of the host's sum
        over the splits.  They go behind the seeds of the other families
        (``postprocess_seed_configs``), which can be faster: one thread that holds a vector
        of the rows (``CuteTileVecHeuristic``), or the default config with the sum in the
        kernel."""
        plan = cls._plan(env, device_ir)
        if plan is None or not plan.short:
            return []
        seeds = cls._row_seeds(env, plan) + cls._long_split_seeds(env, plan)
        return [
            seed
            for first in seeds[:1]
            for seed in _with_host_sums(env.config_spec, first.config)
        ] + seeds[1:]

    @classmethod
    def _row_seeds(cls, env: CompileEnvironment, plan: _CarryRowPlan) -> list[Config]:
        return [
            Config(**cls._seed(env, plan, trip, threads, vec))
            for trip in (1, *plan.trips)
            for threads, vec in plan.layouts
            if trip == 1 or threads in plan.trip_threads
        ]

    @classmethod
    def _long_split_seeds(
        cls, env: CompileEnvironment, plan: _CarryRowPlan
    ) -> list[Config]:
        """The seeds of short rows that give the threads to one split: one for each
        column, and the others to its rows, with 1, 4 and 16 warps a CTA.  Every other
        count that a CTA can have is a factor of two from one of these, a step of a
        search.  4 columns and 100 rows on one warp::

            block = (4, 8, 1)
            for row in range(0, 100, 32):  # four rows of each thread
                ...
                total = cute.arch.warp_reduction_sum(partial, ...)  # of a column

        A thread has one row at a time where the loop stores a reduction of each row in
        one element: the lowering finds no owner for such a store in a lane loop over rows.

        The seeds that put several splits on a warp leave a GPU idle where the splits
        are few and long: 1073 splits of 32 rows and 8 columns are 135 warps for the
        148 SMs of a B200, and take 25 us against 3 us of the four warps here.  Where
        both fill the GPU, either can win.  (A kernel whose splits fill half a warp of
        those seeds or less has no plan, and none of these either.)"""
        spec = env.config_spec
        rows = _cute_static_block_extent(env, plan.loop_block_id) or 0
        loop = spec.block_sizes.block_id_lookup(plan.loop_block_id)
        most = min(rows, loop.max_size)
        seeds = []
        for warps in (1, 4, 16):
            threads = warps * WARP_THREADS // plan.size
            trips = (1,) if plan.stores_row_sums else (*cls.TRIPS, 1)
            trip = next((t for t in trips if t * threads <= most), None)
            if threads > 1 and trip is not None:
                blocks = {plan.grid_block_id: 1, plan.loop_block_id: trip * threads}
                counts = {
                    plan.grid_block_id: 1,
                    plan.loop_block_id: threads,
                    plan.reduction_block_id: plan.size,
                }
                seeds.append(Config(**cls._config(env, plan, blocks, counts, 1)))
        return seeds

    @classmethod
    def _seed(
        cls,
        env: CompileEnvironment,
        plan: _CarryRowPlan,
        trip: int,
        threads: int,
        vec: int,
    ) -> dict[str, Any]:
        """Walk ``trip`` rows at a time on ``threads`` threads of ``vec``
        columns. The grid tile holds as many independent splits as it takes
        to fill at least one warp, one grid thread per split."""
        splits = max(1, WARP_THREADS // threads)
        blocks = {plan.grid_block_id: splits, plan.loop_block_id: trip}
        counts = {
            plan.grid_block_id: splits,
            plan.loop_block_id: 1,
            plan.reduction_block_id: threads,
        }
        seed = cls._config(env, plan, blocks, counts, vec)
        if plan.unpadded:
            seed["cute_unpadded_rows"] = True
        if trip > 1:
            seed["cute_lane_unroll"] = trip
        return seed

    @staticmethod
    def _config(
        env: CompileEnvironment,
        plan: _CarryRowPlan,
        blocks: dict[int, int],
        counts: dict[int, int],
        vec: int,
    ) -> dict[str, Any]:
        """The block sizes ``blocks`` and thread counts ``counts``, by block id, with
        rows in vectors of ``vec`` columns and no schedule of the rows."""
        spec = env.config_spec
        seed: dict[str, Any] = {
            "block_sizes": _seq_config_list(spec.block_sizes, blocks),
            "num_threads": _seq_config_list(spec.num_threads, counts),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {plan.reduction_block_id: vec}
            ),
        }
        if spec.cute_sequence_reduction_blocks:
            seed["cute_reduction_sequence"] = "scalar"
        if spec.cute_resident_reduction_blocks:
            seed["cute_reduction_schedule"] = "scalar"
        return seed


class _RowStream(NamedTuple):
    """A row operand a seed reads once (``row_streams``)."""

    # Its ``load_eviction_policies`` slots.
    slots: list[int]
    # The bytes of the packets the nest loads its rows in at the seed's
    # vector; 0 where it loads them element by element (``_loads_packets``).
    packet_bytes: int
    # The bytes the kernel reads of it.
    nbytes: int


class _RowLoad(NamedTuple):
    """One load of a row stream (``_stream_loads``)."""

    tensor: torch.Tensor
    # The dim of ``tensor`` its row runs along, and that dim's extent.
    dim: int
    extent: int
    # The elements it addresses for one row of one split; None where the
    # subscripts give no such count
    # (``device_ir_analysis._numel_at_unit_tiles``).
    elements: int | None
    # Whether it reads its tensor's row as it lies: without an
    # ``extra_mask``, with ``:`` for the row and integers and tiles for the
    # other subscripts.
    plain: bool


# The row dtypes the nest loads as packets: those whose loads the memory
# lowering marks (``_CUTE_VECTOR_UNROLL_DTYPES``) and the branch-local
# vectorizer, which places the packets of a row whose address the loop
# computes, has a carrier for (``persistent_branch_vec._DTYPE_INFO``): fp16,
# bf16, fp32 and int32.  An int16 row stays on element loads there.
_PACKET_DTYPES = frozenset(
    dtype
    for dtype, element in _CUTE_VECTOR_UNROLL_DTYPES.items()
    if element in _DTYPE_INFO
)


def _stream_loads(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    grid: set[int],
    names: Collection[str],
) -> dict[str, list[_RowLoad]]:
    """Every load of the row streams ``names`` (``row_streams``, by
    ``MemoryOpFact.tensor_name``), read from the graph nodes, whose facts
    name the tensor and whose arguments are the tensor, its subscripts and
    the mask.  A load's row runs along the dim of its last subscript that is
    no axis of ``grid``, the lane ``row_streams`` holds to a unit stride."""
    # The heuristics are imported while ``device_ir`` still is.
    from ....device_ir import MEMORY_OP_FACT_META
    from ....device_ir_analysis import _indexed_region_sizes
    from ....device_ir_analysis import _numel_at_unit_tiles

    loads: dict[str, list[_RowLoad]] = {}
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            facts = node.meta.get(MEMORY_OP_FACT_META)
            if (
                not facts
                or facts[0].kind != "load"
                or facts[0].tensor_name not in names
            ):
                continue
            fact = facts[0]
            # ``load(tensor, index, extra_mask, eviction_policy)``; a
            # stream's every load is of a traced tensor, and walks a row.
            tensor = cast("torch.fx.Node", node.args[0]).meta["val"]
            # A fact's subscripts are the dims that no integer indexes.
            dims = [
                dim
                for dim, subscript in enumerate(cast("list[object]", node.args[1]))
                if not isinstance(subscript, int) and dim < tensor.ndim
            ]
            # The subscripts' values: an integer, a tile (its block size),
            # a slice, or the tensor of a computed or gathered index.
            index = cast(
                "list[object]",
                torch.fx.map_arg(node.args[1], lambda arg: arg.meta["val"]),
            )
            lane = max(
                position
                for position, block_id in enumerate(fact.subscript_block_ids)
                if block_id not in grid
            )
            row = dims[lane]
            loads.setdefault(cast("str", fact.tensor_name), []).append(
                _RowLoad(
                    tensor,
                    row,
                    fact.subscript_extents[lane],
                    # The grid's tiles are the tunable ones: at one split
                    # and one row, the row's elements the load addresses.
                    _numel_at_unit_tiles(
                        env, _indexed_region_sizes(env, tensor, node.args[1])
                    ),
                    node.args[2] is None
                    and all(
                        isinstance(subscript, slice) and subscript == slice(None)
                        if dim == row
                        else isinstance(subscript, (int, torch.SymInt))
                        for dim, subscript in enumerate(index)
                    ),
                )
            )
    return loads


def _loads_packets(
    env: CompileEnvironment, load: _RowLoad, vec: int, size: int
) -> bool:
    """Whether the nest loads the row of ``load`` as packets of ``vec``
    elements, ``size`` being the reduction's length: by what the lowering
    asks of a persistent row's load before it marks it for the branch-local
    vectorizer (``memory_ops._cute_vector_load_ctx``,
    ``_persistent_vec_is_exact_aligned``).

    * The load reads its tensor's row as it lies (``_RowLoad.plain``).  A
      masked load of a persistent row keeps its predicate on each element,
      and so do a row gathered through an index (``x[tile_s, tile_r, perm]``),
      a row of a computed split (``x[tile_s.index + 1, tile_r, :]``), one
      column of a row (``x[..., 0:1]``) and a row from its fifth element on.
      (``hl.arange`` along the row and a slice that starts on a packet do
      load packets, and are left out here with the others.)
    * That row is the reduction's: an operand of one element per row, which
      every column reads, has no packet.
    * A dtype with a packet there (``_PACKET_DTYPES``).
    * Every other stride a multiple of the packet (rows 769 elements apart
      start off one), a dim of one element included, as the lowering has
      it; the row's own stride is one (``row_streams``).
    * A base pointer that is a multiple of the packet's bytes
      (``base_aligned_for_seed``: the example input's, on whose residue
      every binding is keyed).
    """
    tensor = load.tensor
    return (
        load.plain
        and load.extent == size
        and tensor.dtype in _PACKET_DTYPES
        and all(
            isinstance(stride, int) and stride % vec == 0
            for dim, stride in enumerate(tensor.stride())
            if dim != load.dim
        )
        and base_aligned_for_seed(env, tensor, vec * tensor.dtype.itemsize)
    )


class CuteLaneCarryOneWaveHeuristic(AutotunerHeuristic):
    """One seed for a carry row (``CuteLaneCarryRowHeuristic``) whose grid
    runs in one wave: the widest packets at two rows per trip, with a CTA
    count declared to the assembler (``cute_min_blocks_per_mp``) and, where
    the row operands cannot stay in L2, their packets loaded evict-first.
    Appended after every other seed (``postprocess_seed_configs``), and the
    compiler's pick (``ConfigSpec.autotuner_lead_seeds``) where it was timed.

    The count.  A thread of the nest holds the packets of a trip's rows and
    its lanes' partials in registers.  Without a declared count ptxas holds
    the registers under occupancy thresholds of its own, by issuing some of
    a trip's loads behind the arithmetic on the first ones: 2 of the 12
    loads of two rows of six operands (768 columns) and 8 of 12 at four
    rows, 1 of the 9 of two rows of four operands and a weight (1024
    columns).  Their latency then follows the first loads' instead of
    overlapping it.  With a count declared it issues every load of the trip
    first, in 128 registers on the 768 columns and 92 on the 1024 (124 and
    82 without).  What matters is that a count is declared: on these two
    layouts counts of 1, 2 and 4 assemble to the same registers and load
    order, and a search that starts from the seed keeps it or its twin at a
    count of 2, which read the same.  The seed declares the grid's own CTAs
    per SM because that count cannot cost a wave: a lower one lets ptxas
    take registers that leave an SM fewer CTAs than the grid has for it.
    That was seen once, on the 1024-column kernel's 256-thread rows of four
    columns per thread: at a count of 1 ptxas took 66 registers, three CTAs
    per SM where 512 CTAs on 148 SMs need four, and read 30% slower than at
    a count of 4 (63 registers).  On a grid of many waves the registers
    cost resident CTAs instead: at 10960 and 36000 splits a count of 1 or 4
    read 5 to 11% slower than none at one row per trip and 0.5 to 7% at
    two.  No seed there.

    The policy.  The kernel reads its row operands once (``row_streams``).
    Loaded read-only and evict-first, their packets are the lines L2 gives
    up first, ahead of what it held before.  The hint is an eviction
    priority and keeps no line out of L2, but a kernel that runs next and
    reads the same operands again read slower behind it (below).  The seed
    names the policy only where what the kernel reads of the streams
    exceeds L2 together (``_device_l2_bytes``), so that they cannot all stay
    resident whatever the kernel hints, and only on streams the nest loads
    in packets the read-only load takes: 16 and 32 bytes, of rows it loads
    as packets at all (``_loads_packets``).  A weight the rows share and an
    operand that feeds no reduction keep the plain load.

    On B200 (148 SMs, 126.5 MiB of L2), two LayerNorm backward ports, each
    kernel timed behind the port's kernels before it, as the port runs them:

    * 512 splits of 32 rows of 768 columns, three fp32 and three bf16
      streams, 216 MiB.  As the time over the best known config's, behind an
      L2 flush and the sweep of its lines (``autotune_l2_flush_sweep``): the
      layout as the rows' family seeds it 1.37, with the count 1.25, with
      the policy 1.18, with both 1.01 (behind the flush alone 1.44, 1.29
      with the count and 1.01 with both); one row per trip with both 1.24,
      four 1.00 (in 156 registers).  ``HeuristicSearch`` at 10 timed configs
      returned 1.51 of the full search's config without the seed and 1.00
      with it.  The port's six kernels read 103.1 us in that search without
      the seed and 88.1 to 88.8 us in four with it: this kernel 15.6 us
      less, the kernel after next, which reads two of the streams again,
      1.0 us more.
    * 512 splits of 16 rows of 1024 columns, three bf16 streams and an fp32
      one, 80 MiB.  The layout 1.11 behind flush and sweep and 1.53 behind
      the flush alone, with the count 1.06 and 1.30, with both 0.99 and
      1.11.  The kernel after next reads all four streams again, and behind
      the policy it lost more than this one gained: in two 10-config
      searches of the port with the policy on the seed this kernel read
      18.8 and 18.9 us and that one 26.4 and 26.6 us, 45.2 and 45.5 us
      together, against 23.6 and 19.2 us without the seed and 40.7 to 42.9
      us together in twelve recorded searches without it.  With the count
      alone, as the seed is here, two searches returned the seed with
      their own evict-last move on it: 20.9 and 19.7 us, 40.5 and 40.6 us
      together, and 48.2 us for the port's five kernels against 50.4.  As
      the time over the full search's config this kernel went from 1.42 to
      1.26 at 10 configs (1.11 to 1.05 behind flush and sweep) and from
      1.06 to 1.00 at 100.

    Where (``_grid``, ``_minimum``): a row takes whole warps (one split per
    CTA), the loop's rows divide by two and its tile's sums feed only the
    carried values (``_CarryRowPlan.trips``), the grid's extent is static
    and not empty, a searched
    ``cute_min_blocks_per_mp`` is at least the grid's CTAs per SM, and that
    many CTAs of the widest layout leave a thread ``REGISTERS`` registers.
    The seed leads where it was timed (``lead_seed_configs``): on a grid of
    at least a CTA per SM whose streams load 16- and 32-byte packets.  A
    smaller grid, and a row with a stream of narrower packets or one loaded
    element by element (a masked or gathered load, a part of a row, rows
    that start off a packet, a dtype without one), get the seed without the
    mark.  The count follows the SM count, so the binding of a kernel that
    can take the seed is keyed on it (``register_facts``).  It is the count
    of a flat launch, a CTA per split on ``ConfigSpec.num_sm`` SMs: a
    launch of fewer CTAs (``autotune_force_persistent`` makes every config
    persistent) or on more SMs (``persistent_reserved_sms`` leaves them out
    of ``num_sm``) can be declared more CTAs per SM than it runs, within
    the same registers.  Neither was timed.
    """

    name = "cute_lane_carry_one_wave"
    backend = "cute"
    CACHE_SPECIALIZATION_FACTS = frozenset({"config_num_sm"})

    ROWS_PER_TRIP = 2
    # What the declared count has to leave a thread.  The larger of the two
    # nests timed takes 128 registers (two rows of six operands) and the
    # other kernel's count leaves it exactly 128 (it takes 92), so this is
    # the one value that covers the first and admits the second.  It is not
    # derived from a nest's operands: a row of more operands passes with a
    # nest that needs more than the count leaves it, and one of fewer is kept
    # out where its nest would fit.  Neither was timed.
    REGISTERS = 128
    STREAM_POLICY = "nc_l2_first"

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        """The SM count, for a carry row that takes the seed on some device
        (``_grid``).  None with the heuristics disabled, which seed nothing."""
        if env.settings.disable_autotuner_heuristics:
            return frozenset()
        plan = CuteLaneCarryRowHeuristic._plan(env, device_ir)
        if plan is None or cls._grid(env, plan) is None:
            return frozenset()
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def _grid(cls, env: CompileEnvironment, plan: _CarryRowPlan) -> int | None:
        """The grid's extent, one CTA per split, where the seed's conditions
        that do not depend on the device hold: whole warps per row, two rows
        per trip and a static grid that is not empty. None elsewhere."""
        grid = _cute_static_block_extent(env, plan.grid_block_id)
        # block=(8, 4, 1) walks four splits per CTA. Neither its CTA count
        # nor its register budget follows the one-split-per-CTA model here.
        if (
            plan.short
            or cls.ROWS_PER_TRIP not in plan.trips
            or grid is None
            or grid <= 0
        ):
            return None
        return grid

    @classmethod
    def _minimum(
        cls, env: CompileEnvironment, plan: _CarryRowPlan, grid: int
    ) -> int | None:
        """The ``cute_min_blocks_per_mp`` of the seed: the smallest searched
        count that holds the ``grid`` CTAs on the SMs at once; None where
        there is none or it leaves a thread too few registers."""
        spec = env.config_spec
        fragment = spec._flat_fields().get("cute_min_blocks_per_mp")
        if spec.num_sm <= 0 or not isinstance(fragment, EnumFragment):
            return None
        needed = -(-grid // spec.num_sm)
        counts = [
            count
            for count in fragment.choices
            if type(count) is int and count >= needed
        ]
        threads, _vec = plan.layouts[0]
        if not counts or launch_registers(threads, min(counts)) < cls.REGISTERS:
            return None
        return min(counts)

    @classmethod
    def _streams(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        plan: _CarryRowPlan,
        seed: Config,
        rows: int,
    ) -> list[_RowStream] | None:
        """The row operands ``seed`` reads once (``row_streams``), each with
        the packets a thread of the seed's vector loads its rows in
        (``_loads_packets``, of every load of it) and the bytes the kernel
        reads of it: what each of its loads reads of a row
        (``_RowLoad.elements``) for the ``rows`` of the grid's splits
        together, and no more than the operand holds.  So an operand of
        more splits than the grid has counts the splits read, one of two
        planes that the kernel loads both of counts both, and one of an
        element per row counts that element.  The count is of what the
        loads address: a masked load counts its rows whatever its mask
        leaves of them, and two loads count twice what they share, short of
        the operand's size (two loads of an operand's every row count them
        once; two windows that overlap in a wider operand, twice).  None
        for a seed the space does not hold (one of its knobs is pinned)."""
        spec = env.config_spec
        try:
            normalized = spec.normalized_config(seed)
        except InvalidConfig:
            return None
        facts = device_ir.config_memory_op_facts(normalized)
        itemsizes = {
            fact.tensor_name: fact.dtype.itemsize
            for fact in facts
            if fact.kind == "load" and fact.dtype is not None
        }
        sizes = _stream_bytes(facts)
        slots = row_streams(spec, facts)
        _threads, vec = plan.layouts[0]
        grid = {plan.grid_block_id, plan.loop_block_id}
        host_function = device_ir.host_function
        assert host_function is not None
        streams: list[_RowStream] = []
        # The base proof reads the tensors' provenance from the host
        # function, which the seed hooks do not have current.
        with host_function:
            loads = _stream_loads(env, device_ir, grid, slots)
            for name, stream_slots in slots.items():
                itemsize = itemsizes.get(name, 0)
                nbytes = sizes.get(name, 0)
                elements = [load.elements for load in loads[name]]
                read = sum(count for count in elements if count is not None)
                # A load without a count reads what the operand holds.
                if None not in elements:
                    nbytes = min(nbytes, rows * read * itemsize)
                packets = all(
                    _loads_packets(env, load, vec, plan.size) for load in loads[name]
                )
                streams.append(
                    _RowStream(stream_slots, vec * itemsize if packets else 0, nbytes)
                )
        return streams

    @classmethod
    def _readonly(cls, stream: _RowStream) -> bool:
        """Whether the nest loads ``stream`` in packets the read-only load
        takes."""
        policy = CachePolicy.tunable(cls.STREAM_POLICY)
        return policy.vector_helper(stream.packet_bytes) is not None

    @classmethod
    def _stream_policies(
        cls, env: CompileEnvironment, streams: list[_RowStream]
    ) -> list[str] | None:
        """``STREAM_POLICY`` on the load slots of the ``streams`` whose
        packets the read-only load takes, "" on the others; None where the
        target has no read-only packet load, what the kernel reads of the
        streams together fits in L2 or none of them takes the load."""
        spec = env.config_spec
        if (
            not spec.supports_config_key("load_eviction_policies")
            or cls.STREAM_POLICY not in spec.search_surface.eviction_policies()
            or not readonly_packet_load_supported(
                spec.target_device_capability, torch.version.cuda
            )
            or sum(stream.nbytes for stream in streams) <= _device_l2_bytes(env)
        ):
            return None
        policies = [""] * spec.load_eviction_policies.length
        slots = [
            slot for stream in streams if cls._readonly(stream) for slot in stream.slots
        ]
        if not slots or not all(0 <= slot < len(policies) for slot in slots):
            return None
        for slot in slots:
            policies[slot] = cls.STREAM_POLICY
        return policies

    @classmethod
    def planted(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[Config, bool] | None:
        """The seed and whether it is the compiler's pick (a lead seed: one a
        search times right after the promoted default); None where the
        seed's conditions fail."""
        plan = CuteLaneCarryRowHeuristic._plan(env, device_ir)
        grid = None if plan is None else cls._grid(env, plan)
        if plan is None or grid is None:
            return None
        minimum = cls._minimum(env, plan, grid)
        if minimum is None:
            return None
        threads, vec = plan.layouts[0]
        seed = CuteLaneCarryRowHeuristic._seed(
            env, plan, cls.ROWS_PER_TRIP, threads, vec
        )
        seed["cute_min_blocks_per_mp"] = minimum
        rows = _cute_static_block_extent(env, plan.loop_block_id)
        # Two rows per trip divide a static extent (``_plan``).
        assert rows is not None
        streams = cls._streams(env, device_ir, plan, Config(**seed), grid * rows)
        if streams is None:
            return None
        policies = cls._stream_policies(env, streams)
        if policies is not None:
            seed["load_eviction_policies"] = policies
        timed = (
            grid >= env.config_spec.num_sm
            and bool(streams)
            and all(cls._readonly(stream) for stream in streams)
        )
        return Config(**seed), timed

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls.planted(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        planted = cls.planted(env, device_ir)
        return None if planted is None else planted[0]

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        planted = cls.planted(env, device_ir)
        return [] if planted is None else [planted[0]]

    @classmethod
    def lead_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        """The seeds of ``get_seed_configs`` a search times right after the
        promoted default: the seed where it was timed, on a grid of at least
        a CTA per SM whose row streams all load 16- or 32-byte packets."""
        planted = cls.planted(env, device_ir)
        return [planted[0]] if planted is not None and planted[1] else []
