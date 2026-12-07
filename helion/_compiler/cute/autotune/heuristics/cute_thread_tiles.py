"""Tiles of one element per thread for a kernel whose lanes cannot be ordered.

The packet and tile seeds of the pointwise heuristic give a thread several
elements: a packet, or a lane loop over its tile.  A lane loop runs the
elements of a thread one after another, where the program runs every element
of one statement before the next statement.  Two accesses of one tensor that
may meet in different lanes, a write among them, would run out of the
program's order there, and no barrier separates the lanes of one thread, so
the lowering refuses the loop
(``lane_loops.barriers.add_thread_barriers``: "conflicts with another access
of it across the lanes of one lane loop").  An access addressed by loaded
values alone is any lane's element (``out[index[tile]]``): a scatter that
reads what it stores into (``out[where] = out[where] + x[tile]``), two
scatters into one tensor, a gather from the tensor the tile stores.  For such
a kernel the lowering refuses every config with several elements a thread,
along whichever tile: every packet seed and every tile seed.  Seeds of one
element per thread come from two families of their own, each for another
shape of kernel: the pair ``pointwise_min_blocks_seeds`` gives a
one-dimensional tile of more CTAs than stay resident (CTAs of 128 threads),
and the gather tiles of a kernel that is offered predicated element loads
and whose every load along its stride-1 axis gathers there
(``CutePointwiseVecHeuristic._gather_tile_seed_configs``; one direct load of
the row keeps them off).  A search of any other such kernel had its default
config to start from, one warp along each tile, and not that where a
declared minimum makes the default tile hold more elements than threads.

``CuteThreadTileHeuristic`` plants the layouts such a kernel runs in, one
element per thread, for the two CTAs the pointwise seeds thread.  They are
seeds only, and ``postprocess_seed_configs`` appends them after every other
seed, so the seeds a kernel had keep their positions; the class is a seed
family of that postprocessor, not an entry of the ranked registry.
"""

from __future__ import annotations

import math
from types import NoneType
from typing import TYPE_CHECKING
from typing import NamedTuple

from torch.fx import Node

from ....._utils import next_power_of_2
from ....._utils import prev_power_of_2
from .....language.memory_ops import load as language_load
from .....language.memory_ops import store as language_store
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....compile_environment import FixedBlockSizeSource
from ....loop_dependency_checker import _storage_tensors
from ....loop_dependency_checker import memory_write_target
from ....loop_dependency_checker import reaches_through_pointers
from ...thread_budget import MAX_THREAD_BLOCK_DIMS
from .cute import CutePointwiseVecHeuristic
from .cute import _seq_config_list

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


# The elements ``[begin, end)`` a plain integer or a slice of plain bounds
# covers along its dimension; no end is the dimension's.
_Range = tuple[int, "int | None"]


class _Access(NamedTuple):
    """A load, store or atomic of a tensor in the kernel's body.

    ``tensors`` are the storages it may name, each with the (fake) tensor
    viewing it.  ``loose`` says that loaded values alone address it, with at
    most plain integers beside them: no tile, slice or value of the tile
    indices that could confine it to its lane.  ``ranges`` are what its
    plain integers and its slices of plain bounds cover, by tensor dimension.
    """

    tensors: dict[int, torch.Tensor]
    writes: bool
    atomic: bool
    loose: bool
    ranges: tuple[tuple[int, _Range], ...]


def _plain_range(item: object) -> _Range | None:
    if isinstance(item, int):
        return item, item + 1
    if (
        isinstance(item, slice)
        and item.step in (None, 1)
        and isinstance(item.start, (int, NoneType))
        and isinstance(item.stop, (int, NoneType))
    ):
        return item.start or 0, item.stop
    return None


def _subscripts(
    index: object, resolve: Callable[[Node], Node]
) -> tuple[bool, tuple[tuple[int, _Range], ...]]:
    """``_Access.loose`` and ``_Access.ranges`` of a memory op's subscripts."""
    # Imported here: device_ir_analysis reaches device_ir, which imports the
    # backends while it is initialized.
    from ....device_ir_analysis import _reads_memory

    if not isinstance(index, (list, tuple)):
        return False, ()
    loaded = False
    confined = False
    ranges: list[tuple[int, _Range]] = []
    dim = 0
    for item in index:
        if item is None:
            # A new axis addresses no dim of the tensor.
            continue
        if item is Ellipsis:
            # The dims of what follows are not known here.
            return False, tuple(ranges)
        if (plain := _plain_range(item)) is not None:
            ranges.append((dim, plain))
        if isinstance(item, Node) and _reads_memory(item, resolve):
            loaded = True
        elif not isinstance(item, int):
            confined = True
        dim += 1
    return loaded and not confined, tuple(ranges)


def _apart(first: _Range, second: _Range, size: object) -> bool:
    """Whether two ranges of one dimension of ``size`` elements share no
    element.  An integer counted from the dimension's end is the element the
    lowering wraps it to (``_cute_wrap_negative_index``); where the size is
    no plain integer it may be any element, and the ranges may meet."""
    resolved: list[_Range] = []
    for begin, end in (first, second):
        if begin < 0:
            # Only an integer subscript is negative here: a slice's bounds
            # are normalized before the IR holds them.
            if not isinstance(size, int):
                return False
            begin, end = begin + size, begin + size + 1
        resolved.append((begin, end))
    return any(
        end is not None and end <= begin
        for (_, end), (begin, _) in (resolved, resolved[::-1])
    )


def _may_meet(first: _Access, second: _Access) -> bool:
    """Whether two accesses may touch one element.  Not when they name one
    tensor at plain integers or slices that are apart along some dimension
    (``out[0, where]`` and ``out[1, where]``): the lowering records such
    subscripts as regions that are apart, and orders the lanes."""
    shared = first.tensors.keys() & second.tensors.keys()
    if not shared:
        return False
    if any(first.tensors[key] is not second.tensors[key] for key in shared):
        # Two views of one storage: their subscripts do not compare.
        return True
    mine = dict(first.ranges)
    # Apart along some dimension, whichever of the shared tensors is named.
    return not all(
        any(
            dim in mine
            and dim < tensor.ndim
            and _apart(mine[dim], other, tensor.shape[dim])
            for dim, other in second.ranges
        )
        for tensor in (first.tensors[key] for key in shared)
    )


def _lanes_cannot_be_ordered(device_ir: DeviceIR) -> bool:
    """Whether no lane loop over the kernel's body can be ordered: two
    accesses that may touch one element, a write among them and not two
    atomics (the lowering lets two atomics run in either order), of which
    one reaches it through loaded values alone.

    Structure only: it reads the subscripts, not the regions the lowering
    records for them.  Where it can tell, it errs towards False, which
    leaves a kernel the seeds it had.  One scatter alone keeps the program's
    order lane by lane.  A subscript that is a tile, a slice or a value of
    the tile indices may confine a pair to its lane along that tile
    (``out[index[rows], cols]``; ``tile.index[:, None]`` is a load in the
    IR, of the tile itself, and does not count as loaded), so an access with
    one is not counted as any lane's element.  An access through device
    pointers (a stack tensor) is paired with no tensor of the kernel, as in
    the lowering.  Two accesses whose plain integers or slices of plain
    bounds do not overlap along some dimension are apart (``_may_meet``).
    Bounds that are no plain integers are not compared (a size under dynamic
    shapes: ``out[0, where]`` beside ``out[1:n, where]``, and an integer
    counted from the end of a dimension of such a size): it says True of two
    accesses that only such bounds keep apart, and the thread tiles of that
    kernel are two more seeds behind seeds that render.
    """
    # Imported here: both reach device_ir, which imports the backends while
    # it is initialized.
    from ....device_ir import ReductionLoopGraphInfo
    from ....device_ir_analysis import _placeholder_resolver

    graphs = device_ir.graphs
    resolve = _placeholder_resolver(device_ir)
    accesses: list[_Access] = []
    for info in graphs:
        if isinstance(info, ReductionLoopGraphInfo):
            # The rolled form repeats the grid body's statements.
            continue
        for node in info.graph.nodes:
            if node.op != "call_function":
                continue
            if node.target is language_load:
                target = node.args[0]
            elif (target := memory_write_target(node)) is None:
                continue
            if reaches_through_pointers(target):
                continue
            loose, ranges = _subscripts(node.args[1], resolve)
            accesses.append(
                _Access(
                    tensors=_storage_tensors(graphs, info.graph_id, target),
                    writes=node.target is not language_load,
                    atomic=node.target not in (language_load, language_store),
                    loose=loose,
                    ranges=ranges,
                )
            )
    # A pair counts only with an access that loaded values alone address.
    return any(
        (first.writes or second.writes)
        and not (first.atomic and second.atomic)
        and _may_meet(first, second)
        for first in accesses
        if first.loose
        for second in accesses
        if second is not first
    )


class CuteThreadTileHeuristic(AutotunerHeuristic):
    """One element per thread, for a kernel whose lanes cannot be ordered
    (``_lanes_cannot_be_ordered``; see the module docstring).

    Two seeds, for CTAs of ``THREADS`` threads.  The innermost tile takes
    the smallest power of two that covers its extent (a row is one tile), at
    most the CTA; the outermost takes the rest of the threads, one element
    each; a tile between them keeps one element.  What the config does not
    size comes off the CTA first: a tile with a declared minimum
    (``hl.register_block_size``) keeps it, and a tile of literal block size
    (``hl.tile(..., block_size=[None, 32])``) keeps its elements, which the
    planner threads one each while the configured tiles leave it the room.
    A CTA these alone overfill gets no seed, nor do tiles that the launch's
    thread axes do not hold (``MAX_THREAD_BLOCK_DIMS``: the tiles of several
    elements take them in the grid's order).

    Only for a kernel of one root grid with no tile loop inside it.

    A gather of 25-word rows at device addresses into two word planes of one
    table (two scatters into one storage; 24,960 rows, two GB300 devices, the
    kernel's time inside its caller's graph): 10.5 to 11.1 us at tiles of
    ``[8, 32]``, 12.4 to 13.0 us at the default ``[32, 32]``.

    A tile below the grid floor of the search
    (``ConfigSpec.raise_grid_block_minimums``) is planted all the same, as a
    gather tile is: the floor of one tile allows for the others to shrink to
    one element, where a CTA of these tiles holds a thread for every element
    (the 25-word rows above: a floor of 32 rows a CTA, which leaves a search
    the CTAs of 1024 threads alone).
    """

    name = "cute_thread_tiles"
    backend = "cute"
    # The CTAs the pointwise seeds thread.
    THREADS = (CutePointwiseVecHeuristic.NT, 2 * CutePointwiseVecHeuristic.NT)

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        spec = env.config_spec
        grid = spec.kernel_grid_fact
        paths = spec.cute_tile_loop_paths
        if (
            not spec.pointwise_facts
            or grid is None
            or len(grid.roots) != 1
            # A tile loop inside the grid is a second level of its path: a
            # thread would walk that loop's tile beside its one element.
            or len(paths) != 1
            or len(paths[0]) != 1
        ):
            return []
        sized = {block.block_id for block in spec.block_sizes}
        # The grid's tiles, outermost first: those the config sizes, and the
        # elements of those of literal block size.
        grid_ids = grid.roots[0].block_ids
        ids = [block for block in grid_ids if block in sized]
        literal: dict[int, int] = {}
        for block in grid_ids:
            if block not in sized:
                source = env.block_sizes[block].block_size_source
                if not isinstance(source, FixedBlockSizeSource) or not isinstance(
                    source.value, int
                ):
                    return []
                literal[block] = source.value
        if (
            not ids
            or sized != set(ids)
            or not sized <= set(spec.num_threads.valid_block_ids())
            or not _lanes_cannot_be_ordered(device_ir)
        ):
            return []
        blocks = {block: spec.block_sizes.block_id_lookup(block) for block in ids}
        floors = {block: item.min_size for block, item in blocks.items()}
        highs = {block: item._fragment(spec).high for block, item in blocks.items()}
        inner, outer = ids[-1], ids[0]
        row = next_power_of_2(blocks[inner].size_hint)
        seeds: list[Config] = []
        for threads in cls.THREADS:
            # Every tile at its minimum, then the row, then the outermost
            # tile, each within the threads the others leave.
            room = threads // math.prod(literal.values())
            tiles = dict(floors)
            steps = [(inner, row)] + ([(outer, threads)] if outer != inner else [])
            for block, size in steps:
                others = math.prod(tiles.values()) // tiles[block]
                if others <= room:
                    tiles[block] = max(
                        floors[block],
                        min(size, prev_power_of_2(room // others), highs[block]),
                    )
            # The tiles of several elements take the launch's thread axes in
            # the grid's order.
            axes = [
                size
                for block in grid_ids
                if (size := tiles.get(block, literal.get(block, 1))) > 1
            ]
            if (
                math.prod(tiles.values()) > room
                or len(axes) > len(MAX_THREAD_BLOCK_DIMS)
                or any(
                    size > limit
                    for size, limit in zip(axes, MAX_THREAD_BLOCK_DIMS, strict=False)
                )
            ):
                continue
            seed = Config.from_dict(
                {
                    "block_sizes": _seq_config_list(spec.block_sizes, tiles),
                    "num_threads": _seq_config_list(spec.num_threads, tiles),
                }
            )
            if seed not in seeds:
                seeds.append(seed)
        return seeds
