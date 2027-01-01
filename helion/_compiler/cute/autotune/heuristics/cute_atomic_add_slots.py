from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from typing import cast

import torch

from ....._utils import next_power_of_2
from .....language.atomic_ops import plain_relaxed_atomic_add
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....utils import dim_subscripts
from ...atomic_add_targets import LookedUp
from ...atomic_add_targets import slotted_storages
from ...atomic_ops import _CUTE_VECTOR_ATOMIC_HELPERS
from ...emitters.lane_packets import _CUTE_VECTOR_MAX_BYTES
from ...lane_memory_order import unversioned_aot_holds_the_code
from ...loop_nesting import tile_loop_paths
from ...reduction_lanes import WARP_THREADS
from ...thread_budget import MAX_THREADS_PER_BLOCK
from ..config_keys import ATOMIC_ADD_SLOTS_KEY
from .cute import _cute_static_block_extent
from .cute import _seq_config_list

if TYPE_CHECKING:
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR
    from ...loop_nesting import TileLoopPath


@dataclasses.dataclass(frozen=True)
class _Add:
    # The blocks along which it can come back to an element.
    rows: frozenset[int]
    # The block along those elements, if any, and how many of them leave as one add: the
    # widest packet that the GPU has an atomic add for and that a whole row divides into.
    columns: int | None
    width: int


class CuteAtomicAddSlotsHeuristic(AutotunerHeuristic):
    """Offer the registers in which a thread adds up its atomic adds.

    ``cute_atomic_add_slots`` (``cute/atomic_add_slots.py``) is worth nothing in the
    tiles that suit such a kernel otherwise, where a thread adds one row or a few: it
    can only add up rows that it runs itself. So its seed gives each thread
    ``SEED_ROWS`` rows of ::

        for rows, cols in hl.tile([x.size(0), x.size(1)]):
            hl.atomic_add(table, [ids[rows], cols], x[rows, cols])

    and a 16-byte packet of the columns, which leave as one add: with fp32 and 64 columns,
    ``block_sizes=[128, 64]``, ``num_threads=[2, 16]``, ``cute_vector_widths=[1, 4]``.
    The packets of 128 columns take the whole warp: ``block_sizes=[64, 128]``,
    ``num_threads=[1, 32]``. 129 columns have no packets that fill a row, and a thread
    takes one of 32: ``block_sizes=[64, 32]``. Whether the same rows of the table come up
    often is in the values of ``ids``, which the compiler does not see; the search times
    the seed on them.

    Where the add is in a loop inside a tile that also sums a row, the lane loops can
    refuse the seed, as they refuse most seeds there: a trial of the search, no more.

    A seed family of ``postprocess_seed_configs``, not an entry of the ranked registry:
    behind the seeds of all other families, which are what they are without it.

    The search can refuse it for a bf16 table: its accuracy check compares with what the
    kernel gives untuned. Many single adds to one bf16 element lose much of a large sum,
    and the sums here less of it, so the two differ.
    """

    name = "cute_atomic_add_slots"
    backend = "cute"

    SEED_SLOTS = 4
    SEED_ROWS = 64
    # A thread loads so many rows before it adds the first one of them.
    SEED_UNROLL = 4

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        host = device_ir.host_function
        if host is not None:
            with host:
                if slotted_storages(env, device_ir, allow_unbound=True):
                    env.config_spec.cute_atomic_add_slots_enabled = True
        return frozenset()

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        spec = env.config_spec
        if not spec.cute_atomic_add_slots_enabled or unversioned_aot_holds_the_code(
            env
        ):
            # (An exported file has no slots, and takes no packets of adds.)
            return None
        # A cache of such files that gets this binding later ranks its seeds again.
        spec.seeds_rest_on_addresses = True
        adds = cls._adds(env, device_ir)
        columns = {add.columns: add.width for add in adds if add.columns is not None}
        blocks: dict[int, int] = {}
        # (Any other reduction runs in the thread that adds its result.)
        threads = dict.fromkeys(spec.num_threads.valid_block_ids(), 1)
        # (A tile of a fixed size, one row say, leaves the seed nothing to choose.)
        tiled = {*spec.block_sizes.valid_block_ids()}
        for path in tile_loop_paths(device_ir, device_ir.graphs):
            inside = [
                add for add in adds if any(add.rows & tiled & {*loop} for loop in path)
            ]
            if inside and not cls._lay_out(env, path, inside, blocks, threads):
                return None
        if not blocks:
            return None
        for tile in spec.block_sizes:
            if tile.block_id not in blocks:
                blocks[tile.block_id] = cast("int", tile._fragment(spec).default())
                threads.pop(tile.block_id, None)
        # A whole row without a loop takes packets only if its length is a power of two;
        # one trip over the padded row takes them at any length.
        whole_rows: dict[int, int | None] = {}
        for loop in spec.reduction_loops:
            if loop.block_id not in columns:
                continue
            extent = _cute_static_block_extent(env, loop.block_id)
            padded = extent is not None and next_power_of_2(extent) != extent
            whole_rows[loop.block_id] = loop._full_extent_chunk() if padded else None
        # The threads of a warp load rows that lie beside each other, and the next ones in
        # the next lane: with one short row for each access the L2 would read more.
        strided = {block: "strided" for add in adds for block in add.rows}
        values: dict[str, object] = {
            "block_sizes": _seq_config_list(spec.block_sizes, blocks),
            ATOMIC_ADD_SLOTS_KEY: cls.SEED_SLOTS,
            "cute_lane_unroll": cls.SEED_UNROLL,
        }
        for key, sequence, chosen in (
            ("num_threads", spec.num_threads, threads),
            ("cute_vector_widths", spec.cute_vector_widths, columns),
            ("cute_lane_layouts", spec.cute_lane_layouts, strided),
            ("reduction_loops", spec.reduction_loops, whole_rows),
        ):
            own = {
                block: chosen[block]
                for block in sequence.valid_block_ids()
                if block in chosen
            }
            if own:
                values[key] = _seq_config_list(sequence, own)
        return Config.from_dict(values)

    @classmethod
    def _lay_out(
        cls,
        env: CompileEnvironment,
        path: TileLoopPath,
        adds: list[_Add],
        blocks: dict[int, int],
        threads: dict[int, int],
    ) -> bool:
        """Size the tiles of the loops ``path`` around ``adds`` and give them threads;
        whether a block has enough of them."""
        spec = env.config_spec
        rows = {block for add in adds for block in add.rows}
        columns = {add.columns: add.width for add in adds if add.columns is not None}
        tiled = [
            block
            for block in dict.fromkeys(block for loop in path for block in loop)
            if block in spec.block_sizes.valid_block_ids()
        ]
        # A thread adds to the same elements again and again only if its row loop has no
        # loop over columns inside: those of a loop or a slice in the rows' tile,
        #     for cols in hl.tile(x.size(1)): hl.atomic_add(table, [i, cols], ...)
        #     hl.atomic_add(table, [ids[rows], :], x[rows, :])
        # get a thread for each packet of a whole row.
        beside = {
            block for loop in path if rows & {*loop} for block in loop if block in tiled
        }

        def tile(block: int, want: int) -> int:
            fragment = spec.block_sizes.block_id_lookup(block)._fragment(spec)
            return max(fragment.low, min(fragment.high, want))

        # (A tile of columns that is not in ``path`` is in a loop beside it.)
        slices = [
            block
            for block in columns
            if block not in spec.block_sizes.valid_block_ids()
        ]
        taken = 1
        for block in dict.fromkeys([*reversed(tiled), *slices]):
            if block in rows:
                continue
            width = columns.get(block, 1)
            want = max(1, WARP_THREADS // taken) * width
            if block not in beside:
                extent = _cute_static_block_extent(env, block)
                if extent is None:
                    return False
                want = next_power_of_2(extent)
            if block in tiled:
                want = blocks[block] = tile(block, want)
            threads[block] = max(1, want // width)
            taken *= threads[block]
        # The rows get the threads of a warp that the packets leave.
        count = max(1, WARP_THREADS // taken)
        want = cls.SEED_ROWS * count
        for block in reversed([block for block in tiled if block in rows]):
            if block not in blocks:
                blocks[block] = tile(block, want)
                threads[block] = min(count, blocks[block])
            want = max(1, want // blocks[block])
            count = max(1, count // threads[block])
        return taken <= MAX_THREADS_PER_BLOCK

    @classmethod
    def _adds(cls, env: CompileEnvironment, device_ir: DeviceIR) -> list[_Add]:
        host = device_ir.host_function
        assert host is not None
        with host:
            storages = slotted_storages(env, device_ir, allow_unbound=True)
        found = []
        for info in device_ir.graphs:
            for node in info.graph.nodes:
                if not plain_relaxed_atomic_add(node):
                    continue
                target, index, value = node.args[:3]
                assert isinstance(target, torch.fx.Node)
                if id(target.meta["val"].untyped_storage()) not in storages:
                    continue
                table = target.meta["val"]
                assert isinstance(index, (list, tuple))
                # Into a table of one row, the kernel adds at ``[0, cols]`` and looks
                # nothing up.
                index = [
                    part
                    for dim, part in dim_subscripts(table.ndim, index)
                    if not env.known_equal(table.size(dim), 1)
                ]
                elements = LookedUp.by(env, index, device_ir)
                rows = elements.blocks - elements.counted
                added = value.meta["val"] if isinstance(value, torch.fx.Node) else None
                columns = (
                    env.get_block_id(added.shape[-1])
                    if isinstance(added, torch.Tensor) and added.ndim > 0
                    else None
                )
                width = 1
                if columns in rows:
                    columns = None
                elif (
                    columns is not None
                    # (A lookup for each element has its neighbors go anywhere.)
                    and columns not in elements.blocks
                    and table.dtype in _CUTE_VECTOR_ATOMIC_HELPERS
                    and env.known_equal(table.stride(-1), 1)
                ):
                    width = _CUTE_VECTOR_MAX_BYTES // table.dtype.itemsize
                    extent = _cute_static_block_extent(env, columns)
                    while extent is not None and extent % width:
                        width //= 2
                if rows:
                    found.append(_Add(rows, columns, width))
        return found
