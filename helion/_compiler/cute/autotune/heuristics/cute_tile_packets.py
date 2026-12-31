"""Starting configs of plain tile loops: packets inside, threads from there out, and
one thread block for every loop of a launch.

A kernel of tile loops is fastest where its threads move whole packets of the axis that
is contiguous in memory.  How many threads share a tile, how wide the packets are and
how many a thread moves differs from kernel to kernel, so each entry of ``_LAYOUTS`` is
one seed.  A kernel that no other heuristic knows starts its search far from all of
them, at one element per thread and turn, and one that a heuristic knows for one of its
loops may have no config that suits the others.  The seeds stand behind all others but that
of ``cute_repeated_rows``, in a kernel that has fewer than ``ENOUGH_SEEDS`` of those, and
leave the options and the values that a search draws from as they are
(``ConfigSpec.cute_tile_packet_seeds``).
A thread has several elements in them, so there are none where one of these may store
what another one loads or stores (``lanes_may_meet``).  Their packets may be the only
ones of a kernel, so there are none where a launch may have a tensor at another address
than the trace either (``addresses_are_traced``).

The layout follows from the strides of the kernel's loads and stores alone:

* The axes of a loop, with the axes that its threads walk inside a tile, are ranked by
  their stride: the contiguous one first.
* The loop that moves the most bytes sets the thread block.  Its first axis takes as
  many threads as it has room for packets, the next ones what is left.
* The other loops run on the same thread block, since one launch has one.  Each puts
  the block's axes on its own in the way that keeps the most threads busy and leaves the
  widest packets (``loop_orders``: the first axis that has threads is the block's
  first).  A reduction has the block's first axis, which is its own in every loop: the
  tiles of a loop without one run on the axes behind it.  A tile loop inside another one
  comes behind the axes of that one.  (There are no seeds for more than one reduction, for
  more than one tile loop inside another, for a block size that two loops share, or for a
  tile that the kernel fixes at more than one element: its thread axis has no option.)
* A tile grows along the axes behind the contiguous one until a thread moves 16 bytes.
* Neighboring blocks take neighboring tiles in memory: the contiguous axis comes first
  in ``loop_orders`` where the thread block leaves the choice.  Lanes of another axis
  inside the packets' loop need ``cute_vloop_sink``, or no load is a packet.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import TYPE_CHECKING

from ....._utils import cdiv
from ....._utils import next_power_of_2
from ....._utils import prev_power_of_2
from .....autotuner.config_spec import _CUTE_VECTOR_WIDTH_CHOICES
from .....runtime.config import Config
from ....autotuner_heuristics.common import dedupe_configs
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...thread_budget import MAX_THREAD_BLOCK_DIMS
from .cute import _seq_config_list
from .cute_nest_storage import addresses_are_traced
from .cute_nest_storage import lanes_may_meet

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .....autotuner.config_spec import ConfigSpec
    from .....autotuner.config_spec import KernelGridFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR

#: The threads of a tile, the bytes of a packet and the packets of a thread.  The first
#: two suit most copies and conversions; the others were chosen by turns, each for the
#: most kernels that were still far from their best layout (74 kernels on a GB300: the
#: best of the eight is 4% behind the best that is known, in the mean).
_LAYOUTS = (
    (128, 32, 1),
    (128, 16, 1),
    (32, 32, 4),
    (512, 32, 2),
    (32, 8, 1),
    (256, 8, 4),
    (128, 32, 4),
    (256, 8, 2),
)
#: The bytes that a thread moves at least, where its tile has room for them.
_THREAD_BYTES = 16
#: The thread axes of a launch.
_THREAD_AXES = len(MAX_THREAD_BLOCK_DIMS)


@dataclass(frozen=True)
class _Axis:
    """An axis with threads or packets: its size, a hint where it is dynamic, the
    widest element of the accesses that are contiguous along it, and whether the threads
    reduce along it."""

    block_id: int
    size: int
    itemsize: int
    reduced: bool


@dataclass(frozen=True)
class _Loop:
    """A root loop: its axes by stride, the contiguous one first; the axes of its own
    tile, and that of a tile loop inside it.  ``slot`` is the place of its tile in
    ``loop_orders``, where the order of these axes is free."""

    axes: tuple[_Axis, ...]
    tiles: tuple[int, ...]
    nested: tuple[int, ...]
    slot: int | None

    def tiles_in_order(self) -> list[int]:
        """The axes of its tile that have more than one element, in the order in which
        they take thread axes, or by stride where that order is free."""
        by_stride = [
            axis.block_id
            for axis in self.axes
            if axis.block_id in self.tiles and axis.size > 1
        ]
        return sorted(by_stride) if self.slot is None else by_stride


@dataclass
class _Layout:
    """What a seed gives the axes of the loops, by block, and the order of each loop's
    axes, by its place in ``loop_orders``."""

    tiles: dict[int, int]
    threads: dict[int, int]
    widths: dict[int, int]
    orders: dict[int, list[int]]
    #: The thread block of the launch.
    block: list[int]
    #: Whether a loop walks lanes of another axis inside its packets' loop.
    sink: bool = False


def _loops(env: CompileEnvironment, grid: KernelGridFact) -> list[_Loop]:
    """The loops with threads, the one that moves the most bytes first; none where the
    thread axes of the kernel are not known here (module docstring)."""
    spec = env.config_spec
    if spec.cute_tile_symbolic_fixed_blocks or any(
        size != 1 for size in spec.cute_tile_fixed_block_sizes.values()
    ):
        return []
    owner: dict[int, int] = {}
    for root in grid.roots:
        for block_id in root.block_ids:
            if owner.setdefault(block_id, root.root_graph_id) != root.root_graph_id:
                return []
    tiles = set(owner)
    for path in spec.cute_tile_strategy_paths:
        for block_id in itertools.chain(*path[1:]):
            if owner.setdefault(block_id, owner[path[0][0]]) != owner[path[0][0]]:
                return []
    # (A ragged axis has no size of its own: the hint is what its threads go by.)
    size = {
        block_id: spec.num_threads.block_id_lookup(block_id).size_hint
        for block_id in spec.num_threads.valid_block_ids()
    }
    for block_id in spec.block_sizes.valid_block_ids():
        if block_id not in size:
            # (A loop that one thread walks in tiles.)
            return []
        bounds = spec.block_sizes.block_id_lookup(block_id).registered_bounds
        if bounds is not None:
            size[block_id] = min(size[block_id], bounds[1])
    reductions = {block_id for block_id in size if env.block_sizes[block_id].reduction}
    if len(reductions) > 1 or not size.keys() <= owner.keys() | reductions:
        return []
    # The loops that reduce, and those that load or store a whole slice along that axis.
    reducing = {
        owner[path[0][0]]
        for path, reduced in spec.cute_tile_loop_path_reductions.items()
        if reduced & reductions
    }
    stride: dict[int, int] = {}
    itemsize: dict[int, int] = {}
    moved = dict.fromkeys((root.root_graph_id for root in grid.roots), 0)
    root_of = dict(grid.graph_to_root)
    for fact in spec.memory_op_facts:
        root = root_of.get(fact.graph_id)
        if root is None or fact.dtype is None:
            continue
        # (The last names the axis of a whole slice, ``x[tile, :].sum(-1)``.)
        axes = [
            next((block_id for block_id in named if block_id is not None), None)
            for named in zip(
                fact.subscript_block_ids,
                fact.subscript_affine_block_ids,
                fact.indexed_block_ids,
                strict=True,
            )
        ]
        moved[root] += fact.dtype.itemsize * math.prod(
            size.get(block_id, 1) for block_id in axes if block_id is not None
        )
        for block_id, step in zip(axes, fact.subscript_strides, strict=True):
            if block_id is None:
                continue
            if block_id in reductions:
                reducing.add(root)
            if step:
                stride[block_id] = min(step, stride.get(block_id, step))
            if step == 1:
                itemsize[block_id] = max(fact.dtype.itemsize, itemsize.get(block_id, 1))
    # An axis that no access names is the innermost where the threads walk it (a
    # reduction, say), and the outermost where it is a tile's.  An axis of one element
    # has the stride of the next one, which is contiguous then.
    ranked = sorted(
        size,
        key=lambda block_id: (
            size[block_id] == 1,
            stride.get(block_id, math.inf if block_id in tiles else 0),
            -block_id,
        ),
    )
    loops = []
    for root in sorted(moved, key=lambda root: -moved[root]):
        axes = tuple(
            _Axis(
                block_id,
                size[block_id],
                itemsize.get(block_id, 4),
                block_id in reductions,
            )
            for block_id in ranked
            if (root in reducing if block_id in reductions else owner[block_id] == root)
        )
        if not axes:
            continue
        ids = {axis.block_id for axis in axes}
        nested = tuple(sorted(ids - tiles - reductions))
        if len(nested) > 1:
            return []
        slot = next(
            (
                index
                for index, order in enumerate(spec.loop_orders)
                if ids <= set(order.block_ids)
            ),
            None,
        )
        loops.append(_Loop(axes, tuple(sorted(ids & tiles)), nested, slot))
    return loops


def _share_block(
    loop: _Loop, reduced: int, block: list[int], packet: int
) -> tuple[dict[int, int], list[int]]:
    """The threads of each axis of a loop on a thread block that another loop has set
    (its axis for a reduction, and those for tiles), and the order of the tile's axes: as
    many busy threads as the axes have room for, then the widest packets."""
    first = loop.axes[0]
    room = {axis.block_id: next_power_of_2(axis.size) for axis in loop.axes}
    given = {axis.block_id: reduced if axis.reduced else 1 for axis in loop.axes}
    tiles = loop.tiles_in_order()
    nested = tuple(block_id for block_id in loop.nested if room[block_id] > 1)
    count = min(len(block), len(tiles) + len(nested))
    pick = itertools.combinations if loop.slot is None else itertools.permutations

    def value(way: tuple[int, ...]) -> tuple[int, int]:
        lanes = given | dict(zip(way, block, strict=False))
        busy = math.prod(min(lanes[block_id], room[block_id]) for block_id in lanes)
        held = room[first.block_id] // min(lanes[first.block_id], room[first.block_id])
        return busy, min(held * first.itemsize, packet)

    # (Of two ways alike the first one, where the contiguous axis has the first axis.)
    way = max(
        (
            (*outer, *inner)
            for inner in dict.fromkeys(((), nested))
            if len(inner) <= count
            for outer in pick(tiles, count - len(inner))
        ),
        key=value,
    )
    order = [*way, *(block_id for block_id in tiles if block_id not in way)]
    return (
        given | dict(zip(way, block, strict=False)),
        [block_id for block_id in order if block_id not in nested],
    )


def _lay_out(
    loops: list[_Loop],
    packed: set[int],
    *,
    threads: int,
    packet: int,
    packets: int,
) -> _Layout | None:
    """The layout of every loop on one thread block (module docstring), or None where
    a launch has no room for that block."""
    layout = _Layout({}, {}, {}, {}, [])
    # The sizes of the thread block's axes: that of a reduction, and the tiles'.
    reduced = 1
    block: list[int] = []
    for loop in loops:
        first, *outer = loop.axes
        room = next_power_of_2(first.size)
        width = 1
        if first.block_id in packed:
            width = min(
                prev_power_of_2(first.size),
                max(1, packet // first.itemsize),
                max(_CUTE_VECTOR_WIDTH_CHOICES),
            )
        held = width * packets
        if not layout.block:
            lanes = [min(threads, prev_power_of_2(cdiv(first.size, held)))]
            for axis in outer[: _THREAD_AXES - 1]:
                left = threads // math.prod(lanes)
                lanes.append(min(left, next_power_of_2(axis.size)))
            lanes += [1] * (len(loop.axes) - len(lanes))
            given = {
                axis.block_id: own for axis, own in zip(loop.axes, lanes, strict=True)
            }
            order = loop.tiles_in_order()
            block = [
                given[block_id]
                for block_id in (*order, *loop.nested)
                if given[block_id] > 1
            ]
            reduced = math.prod(
                given[axis.block_id] for axis in loop.axes if axis.reduced
            )
            layout.block = [reduced, *block] if reduced > 1 else block or [1]
            if len(layout.block) > _THREAD_AXES or any(
                size > limit
                for size, limit in zip(
                    layout.block, MAX_THREAD_BLOCK_DIMS, strict=False
                )
            ):
                return None
        else:
            given, order = _share_block(loop, reduced, block, packet)
            lanes = [given[axis.block_id] for axis in loop.axes]
        if loop.slot is not None:
            layout.orders[loop.slot] = order
        lanes[0] = min(lanes[0], room)
        held = min(held, room // lanes[0])
        if first.block_id in packed:
            layout.widths[first.block_id] = width = min(width, held)
        layout.threads[first.block_id] = lanes[0]
        layout.tiles[first.block_id] = lanes[0] * held
        moved = held * first.itemsize
        for axis, own in zip(outer, lanes[1:], strict=True):
            room = next_power_of_2(axis.size)
            own = min(own, room)
            held = 1
            while own > 1 and moved < _THREAD_BYTES and own * held < room:
                held *= 2
                moved *= 2
            layout.threads[axis.block_id] = own
            layout.tiles[axis.block_id] = own * held
            layout.sink |= held > 1 and width > 1
    return layout


def _order_config(block_ids: Sequence[int], order: list[int] | None) -> list[int]:
    """An entry of ``loop_orders``: ``order``, then the axes that have no threads."""
    if order is None:
        return [*range(len(block_ids))]
    rest = [block_id for block_id in block_ids if block_id not in order]
    return [list(block_ids).index(block_id) for block_id in [*order, *rest]]


class CuteTilePacketsHeuristic(AutotunerHeuristic):
    """``postprocess_seed_configs`` appends these behind the seeds that know more of
    the kernel."""

    name = "cute_tile_packets"
    backend = "cute"
    #: A kernel with this many seeds has a good one among them: on a GB300 a search of
    #: 30 seconds gained up to 2.2 times where there were fewer (33 kernels, 1.15 times
    #: in the mean), and nothing where there were as many or more (24 kernels).
    ENOUGH_SEEDS = 12

    @staticmethod
    def _applies(spec: ConfigSpec) -> bool:
        """A kernel that launches ordinary threads on the elements of its tiles."""
        return (
            bool(spec.num_threads.valid_block_ids())
            and spec.supports_config_key("cute_vector_widths")
            and not spec.matmul_facts
            and spec.cute_mma_dag is None
            and not spec.cute_fragment_thread_root_ids
            and not spec.cute_topk_search_enabled
        )

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        spec = env.config_spec
        grid = spec.kernel_grid_fact
        if (
            grid is None
            or not cls._applies(spec)
            or lanes_may_meet(env, device_ir, grid)
        ):
            return []
        host_function = device_ir.host_function
        assert host_function is not None  # (``lanes_may_meet`` without one.)
        with host_function:
            if not addresses_are_traced(env, device_ir):
                return []
        loops = _loops(env, grid)
        if not loops:
            return []
        packed = set(spec.cute_vector_widths.valid_block_ids())
        ordered = spec.supports_config_key("loop_orders")
        seeds = []
        for threads, packet, packets in _LAYOUTS:
            layout = _lay_out(
                loops, packed, threads=threads, packet=packet, packets=packets
            )
            if layout is None:
                continue
            seed: dict[str, object] = {
                "num_threads": _seq_config_list(spec.num_threads, layout.threads),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths, layout.widths
                ),
            }
            if spec.block_sizes.valid_block_ids():
                seed["block_sizes"] = _seq_config_list(spec.block_sizes, layout.tiles)
            if ordered and layout.orders:
                seed["loop_orders"] = [
                    _order_config(item.block_ids, layout.orders.get(slot))
                    for slot, item in enumerate(spec.loop_orders)
                ]
            if layout.sink and spec.supports_config_key("cute_vloop_sink"):
                seed["cute_vloop_sink"] = True
            seeds.append(Config.from_dict(seed))
        if seeds:
            spec.seeds_rest_on_addresses = True
        return dedupe_configs(seeds)
