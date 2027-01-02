from __future__ import annotations

import contextlib
import dataclasses
import math
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.utils import _pytree as pytree

from ....._utils import next_power_of_2
from .....exc import InvalidConfig
from .....language import _tracing_ops
from .....language.atomic_ops import plain_relaxed_atomic_add
from .....language.memory_ops import load
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....fx_side_effects import is_impure_node
from ....indexing_strategy import is_block_size_index
from ....utils import dim_subscripts
from ...atomic_add_targets import LookedUp
from ...atomic_add_targets import looked_up_storages
from ...atomic_add_targets import slotted_storages
from ...atomic_add_targets import with_sums
from ...atomic_ops import _CUTE_VECTOR_ATOMIC_HELPERS
from ...atomic_ops import _CUTE_VECTOR_ATOMIC_MIN_CAPABILITY
from ...emitters.lane_packets import _CUTE_VECTOR_MAX_BYTES
from ...flat_gather_lane import base_aligned_for_seed
from ...lane_memory_order import unversioned_aot_holds_the_code
from ...loop_nesting import tile_loop_paths
from ...memory_ops import cute_vector_strides_aligned
from ...reduction_lanes import WARP_THREADS
from ...state import cute_env_state
from ...thread_budget import MAX_THREADS_PER_BLOCK
from ...transposed_stores import root_tile_begin
from ..config_keys import ATOMIC_ADD_SLOTS_KEY
from .cute import _cute_static_block_extent
from .cute import _seq_config_list
from .cute_launch_bounds import divides_an_index
from .cute_launch_bounds import keeps_default
from .cute_launch_bounds import same_in_any_tile
from .cute_nest_storage import accesses_traced_tensors
from .cute_nest_storage import addresses_are_traced

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Mapping

    from .....autotuner.config_spec import ConfigSpec
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR
    from ...loop_nesting import TileLoopPath


# An inner loop, and what it names of the tile around it: ``i = ids[rows]`` ahead of it, and
# the number of ``rows`` that index a tensor inside. (``block_size_value_block_ids`` finds
# a number that is used as a value.)
_LOOPS_AND_SIZES = frozenset(
    {_tracing_ops._for_loop, _tracing_ops._new_var, torch.ops.aten.sym_size.int}
)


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

    Without a search a kernel of one such add runs in this layout without the registers,
    with fewer rows for each thread where it has few of them (``unsearched_config``), and
    with the threads of a warp along the last axis of the values (``_lay_out``). One of a
    type of 4 or 8 bytes does so only in the loop above, with ``rows`` ahead of ``cols``
    (``_has_rows_first``).
    """

    name = "cute_atomic_add_slots"
    backend = "cute"

    SEED_SLOTS = 4
    SEED_ROWS = 64
    # A thread loads so many rows before it adds the first one of them.
    SEED_UNROLL = 4
    # Without a search, the blocks that an SM gets for each row of a thread. More blocks
    # take longer to launch, more rows longer to run. (On a GB300 the times were the same
    # in the mean from 2 to 6.)
    UNSEARCHED_BLOCKS_PER_ROW = 2
    CACHE_SPECIALIZATION_FACTS = frozenset({"config_num_sm"})

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        host = device_ir.host_function
        if host is None:
            return frozenset()
        with host:
            storages = looked_up_storages(env, device_ir, allow_unbound=True)
        if with_sums(storages):
            env.config_spec.cute_atomic_add_slots_enabled = True
        if (
            env.settings.autotune_effort != "none"
            or not storages
            or keeps_default(env)
            or env.config_spec.has_explicit_pdl
            # With indices of 64 bits an inner loop over 48 columns, in a tile of 64, adds
            # the elements of its packets one by one, each behind ``if cols < 48``.
            or env.index_dtype is not torch.int32
        ):
            return frozenset()
        # Ask while the kernel binds, with its arguments at hand. ``unsearched_config`` can
        # run before the key of the binding is complete, when no tensor is known to be
        # apart from another, or to start where a packet does.
        with host:
            adds = cls._adds(env, device_ir, storages, proven=True)
        if not (
            _is_one_add(device_ir, adds)
            and _no_axis_has_one_thread(env, device_ir, adds)
            and all(
                _target(node).dtype.itemsize == 2 or _has_rows_first(device_ir, add)
                for node, add in adds.items()
            )
        ):
            return frozenset()
        cute_env_state(env).unsearched_atomic_add = next(iter(adds.values()))
        # (It counts the SMs.)
        return cls.CACHE_SPECIALIZATION_FACTS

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
        host = device_ir.host_function
        assert host is not None
        with host:
            storages = slotted_storages(env, device_ir, allow_unbound=True)
        adds = cls._adds(env, device_ir, storages).values()
        layout = cls._layout(env, device_ir, adds, cls.SEED_ROWS)
        if layout is None:
            return None
        blocks = {"block_sizes": layout.pop("block_sizes")}
        slots = {ATOMIC_ADD_SLOTS_KEY: cls.SEED_SLOTS}
        return Config.from_dict({**blocks, **slots, **layout})

    @classmethod
    def unsearched_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        """What a kernel runs without a search if one such add is all that it writes::

            for rows, cols in hl.tile([x.size(0), x.size(1)]):
                hl.atomic_add(table, [ids[rows], cols], x[rows, cols])

        The reference config has tiles of [32, 32] and adds each element by itself. To one
        of bf16 or fp16 that is a loop, which compares and swaps the word around it until
        no other thread has changed it meanwhile. The seed's layout adds 16 bytes of a row
        with one instruction::

            _cute_red_add_bf16_vec((table.iterator + ...).llvm_ptr, lane_adds)

        A block has one warp, or a thread for each packet of a row that it holds whole. A
        thread gets one row, then two, four and so on, up to those of the seed, while an SM
        has more than ``UNSEARCHED_BLOCKS_PER_ROW`` blocks for each of these rows.

        Without the seed's slots: each element still gets one atomic add for each row. In a
        sum of several rows fp32 can overflow where those do not.
        """
        host = device_ir.host_function
        spec = env.config_spec
        add = cute_env_state(env).unsearched_atomic_add
        if host is None or add is None or keeps_default(env):
            return None
        # The layout rests on where the table starts. A cache whose exported files launch for
        # a table at any address can take the binding later, and ranks the seeds again.
        spec.seeds_rest_on_addresses = True
        if unversioned_aot_holds_the_code(env):
            return None
        # (Asked outside the bind, too, by the host code of another kernel, say.)
        with contextlib.nullcontext() if env.has_current() else env, host:
            if not _adds_alike_in_any_tile(env, device_ir):
                return None
            rows = 1
            layout = cls._layout(env, device_ir, (add,), rows, searched=False)
            while (
                layout is not None
                and rows < cls.SEED_ROWS
                and _blocks_of_the_launch(spec, layout)
                > cls.UNSEARCHED_BLOCKS_PER_ROW * rows * spec.num_sm
            ):
                rows *= 2
                layout = cls._layout(env, device_ir, (add,), rows, searched=False)
            if layout is None:
                return None
            layout["cute_lane_unroll"] = min(rows, cls.SEED_UNROLL)
            # In ``for cols, rows in hl.tile(...)`` the rows of a thread would be the
            # inner loop, and each of its columns an add of its own.
            if add.width > 1 and spec.loop_orders:
                layout["loop_orders"] = [
                    sorted(
                        range(len(loop.block_ids)),
                        key=lambda axis, loop=loop: loop.block_ids[axis] == add.columns,
                    )
                    for loop in spec.loop_orders
                ]
            try:
                return spec.normalized_config(
                    {**spec.default_config().config, **layout}
                )
            except InvalidConfig:
                return None

    @classmethod
    def _layout(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        adds: Collection[_Add],
        rows_a_thread: int,
        *,
        searched: bool = True,
    ) -> dict[str, object] | None:
        """The options of a layout whose threads add ``rows_a_thread`` rows each, in
        packets; None for a kernel without a loop over such rows. ``searched`` keeps the
        tiles in the range of the search, whose smallest tile of a long axis has more rows
        (``BlockSizeSpec.autotuner_min``) than the kernel's own limit."""
        spec = env.config_spec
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
            if inside and not cls._lay_out(
                env, path, inside, rows_a_thread, blocks, threads, searched
            ):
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
            # (Without a search, a row of 2048 as well. Else ``ConfigSpec.normalize`` has it
            # run in two trips of 1024, where a thread has a few single elements in each.)
            one_trip = extent is not None and (
                next_power_of_2(extent) != extent
                or (not searched and extent > MAX_THREADS_PER_BLOCK)
            )
            whole_rows[loop.block_id] = loop._full_extent_chunk() if one_trip else None
        # The threads of a warp load rows that lie beside each other, and the next ones in
        # the next lane: with one short row for each access the L2 would read more.
        strided = {block: "strided" for add in adds for block in add.rows}
        values: dict[str, object] = {
            "block_sizes": _seq_config_list(spec.block_sizes, blocks),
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
        return values

    @classmethod
    def _lay_out(
        cls,
        env: CompileEnvironment,
        path: TileLoopPath,
        adds: list[_Add],
        rows_a_thread: int,
        blocks: dict[int, int],
        threads: dict[int, int],
        searched: bool,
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
            size = spec.block_sizes.block_id_lookup(block)
            fragment = size._fragment(spec)
            low = fragment.low if searched else size.min_size
            return max(low, min(fragment.high, want))

        # (A tile of columns that is not in ``path`` is in a loop beside it.)
        slices = [
            block
            for block in columns
            if block not in spec.block_sizes.valid_block_ids()
        ]
        order = [*reversed(tiled), *slices]
        if not searched:
            # The last axis of the values gets the threads of a warp first. In
            #     for cols, planes, rows in hl.tile([x.size(2), x.size(0), x.size(1)]):
            #         hl.atomic_add(table, [planes, ids[rows], cols], x[planes, rows, cols])
            # they would take 32 ``planes`` otherwise, and load one element of each: 166 us
            # on a GB300 for a kernel of int64, and 60 in the reference config.
            order.sort(key=lambda block: block not in columns)
        taken = 1
        for block in dict.fromkeys(order):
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
        want = rows_a_thread * count
        for block in reversed([block for block in tiled if block in rows]):
            if block not in blocks:
                blocks[block] = tile(block, want)
                threads[block] = min(count, blocks[block])
            want = max(1, want // blocks[block])
            count = max(1, count // threads[block])
        return taken <= MAX_THREADS_PER_BLOCK

    @classmethod
    def _adds(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        storages: Collection[int],
        *,
        proven: bool = False,
    ) -> dict[torch.fx.Node, _Add]:
        """The adds into ``storages`` that can come back to an element. With ``proven``,
        each in the packets that it leaves in for sure (``_packet_at_once``)."""
        found = {}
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
                    if proven:
                        width = _packet_at_once(env, device_ir, node, columns, width)
                if rows:
                    found[node] = _Add(rows, columns, width)
        return found


def _packet_at_once(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    add: torch.fx.Node,
    columns: int,
    width: int,
) -> int:
    """How many neighbors of a row of its table ``add`` adds with one instruction, at most
    ``width``. Any other add leaves element by element, whatever ``cute_vector_widths``
    says. (Asked while the kernel binds, with its arguments at hand.)

    The GPU has that instruction from sm_90 on, for packets that start on a multiple of
    their size. So the rows of the table start on one, a slice of a row does, too, and a
    tile of the columns starts at their first one. The last packet is as full as the
    others.

    A slice has packets if its length is a power of two, or in one trip over the padded row
    (``_layout``). One of six elements is too short for such a loop, and they leave one by
    one.

    Under ``fast_math``, ``torch.where(mask, x, 0)`` into a table of zeros leaves the zeros
    out (``_cute_where_zero_elision``), and the others go one by one."""
    target, index, value = add.args[:3]
    assert isinstance(target, torch.fx.Node)
    assert isinstance(index, (list, tuple))
    table = target.meta["val"]
    spec = env.config_spec
    capability = spec.target_device_capability
    extent = _cute_static_block_extent(env, columns)
    in_one_trip = {
        loop.block_id for loop in spec.reduction_loops if loop._full_extent_chunk()
    }
    if (
        capability is None
        or capability < _CUTE_VECTOR_ATOMIC_MIN_CAPABILITY
        or extent is None
        or (
            next_power_of_2(extent) != extent
            and columns not in {*spec.block_sizes.valid_block_ids(), *in_one_trip}
        )
        or (
            env.settings.fast_math
            and isinstance(value, torch.fx.Node)
            and value.target is torch.ops.aten.where.self
        )
    ):
        return 1
    _dim, last = dim_subscripts(table.ndim, index)[-1]
    # (Not ``begin == 0`` of an int argument. It would compile the kernel for the number of
    # the first call.)
    begin: object = None
    if isinstance(last, slice):
        if last.step is None or (type(last.step) is int and last.step == 1):
            begin = 0 if last.start is None else last.start
    elif isinstance(last, torch.fx.Node) and is_block_size_index(last.meta["val"]):
        if _tile_begins_at_zero(env, device_ir, columns):
            begin = 0
    if type(begin) is not int:
        return 1
    while width > 1 and not (
        begin % width == 0
        and base_aligned_for_seed(env, table, width * table.dtype.itemsize)
        and cute_vector_strides_aligned(env, table, table.ndim - 1, width)
    ):
        width //= 2
    return width


def _tile_begins_at_zero(
    env: CompileEnvironment, device_ir: DeviceIR, block: int
) -> bool:
    """Whether the loop over the tiles of ``block`` starts at zero, in any nest."""
    # The heuristics are imported while ``device_ir`` still is.
    from ....device_ir import control_flow_parent_entries
    from ....device_ir import device_loop_bounds

    if any(block in blocks for blocks in device_ir.grid_block_ids):
        return root_tile_begin(device_ir, block) == 0
    parents = {
        graph_id: entry[0]
        for graph_id, entry in control_flow_parent_entries(device_ir.graphs).items()
    }
    bounds = [device_loop_bounds(info, parents, block) for info in device_ir.graphs]
    found = [bound for bound in bounds if bound is not None]
    return bool(found) and all(
        isinstance(begin, (int, torch.SymInt)) and env.known_equal(begin, 0)
        for begin, _end in found
    )


def _is_one_add(device_ir: DeviceIR, adds: Mapping[torch.fx.Node, _Add]) -> bool:
    """Whether the kernel has a single relaxed add, one of ``adds``, that leaves its thread
    with one instruction. ``adds`` have the packets that they leave in for sure
    (``_packet_at_once``).

    An element of fp16 or bf16 that leaves by itself is a loop in the generated code
    (``atomic_helpers._swap_half``)::

          ld.global.b32 seen, [$1];
        swap:
          add.bf16x2 next, seen, $3;
          ...
          atom.relaxed.gpu.global.cas.b32 old, [$1], seen, next;
          ...
          @again bra swap;

    Each turn waits for the old word. A thread with eight rows runs eight such loops one
    after another, where eight threads of the reference config run them side by side: one
    column of 900,000 rows of bf16 into 300,000 takes 18 us with one row a thread, 39 with
    eight and 148 with 64. Every other add, a packet of bf16 too, is one instruction that
    gives nothing back, and the thread goes on behind it.

    Of two adds, one can lose its packets to the other: two into one table, or into two
    along different last axes.

    An inner loop runs what it computes in the lanes of a packet, for each element. In ::

        for rows in hl.tile(x.size(0)):
            for cols in hl.tile(x.size(1)):
                hl.atomic_add(table, [ids[rows], cols], x[rows, cols])

    a thread would wait for one ``ids[rows]`` after another: a kernel of fp32 took 554 us
    so on a GB300, and 133 in the reference config. And around ``torch.floor(place)`` in
    ``ids[rows]``'s place, the adds of bf16 would leave one by one. So each index comes from
    the block's own tile, those of the values as well (``x[others[rows], cols]``).

    That leaves out the loops in the other order, too, where each block goes through all
    rows::

        for cols in hl.tile(x.size(1)):
            for rows in hl.tile(x.size(0)):
                hl.atomic_add(table, [ids[rows], cols], x[rows, cols])

    Its one warp would do the work of up to 1024 threads: 385 rows of 128 columns took
    200 us on a GB300, and 16 in the reference config."""
    # The heuristics are imported while ``device_ir`` still is.
    from ....device_ir import ForLoopGraphInfo
    from ....device_ir import ReductionLoopGraphInfo

    found = [
        (info, node)
        for info in device_ir.graphs
        for node in info.graph.nodes
        if plain_relaxed_atomic_add(node)
    ]
    # (A whole row has a second graph, with the same add in a loop.)
    written = [
        node for info, node in found if not isinstance(info, ReductionLoopGraphInfo)
    ]
    return len(written) == 1 and all(
        node in adds
        and (_target(node).dtype.itemsize != 2 or adds[node].width > 1)
        and not (
            isinstance(info, ForLoopGraphInfo)
            and _computes_an_index(device_ir, info.graph)
        )
        for info, node in found
    )


def _target(add: torch.fx.Node) -> torch.Tensor:
    table = add.args[0]
    assert isinstance(table, torch.fx.Node)
    return table.meta["val"]


def _computes_an_index(device_ir: DeviceIR, loop: torch.fx.Graph) -> bool:
    """Whether an index that the inner ``loop`` loads or adds at is computed in a loop. If
    not, each part of it is a tile or comes from the block's own tile."""
    # The heuristics are imported while ``device_ir`` still is.
    from ....device_ir import ForLoopGraphInfo
    from ....device_ir_analysis import _placeholder_resolver

    resolve = _placeholder_resolver(device_ir)
    inner = {
        info.graph for info in device_ir.graphs if isinstance(info, ForLoopGraphInfo)
    }
    for node in loop.nodes:
        if node.target is not load and not plain_relaxed_atomic_add(node):
            continue
        index = node.args[1]
        assert isinstance(index, (list, tuple))
        for part in index:
            if not isinstance(part, torch.fx.Node) or is_block_size_index(
                part.meta["val"]
            ):
                continue
            source = resolve(part)
            while source.target is _tracing_ops._new_var:
                source = resolve(source.all_input_nodes[0])
            if source.graph in inner:
                return True
    return False


def _no_axis_has_one_thread(
    env: CompileEnvironment, device_ir: DeviceIR, adds: Mapping[torch.fx.Node, _Add]
) -> bool:
    """Whether the axes of the values get threads: those of the tiles do, and the last one.

    In ::

        for rows in hl.tile(x.size(0)):
            hl.atomic_add(table, [ids[rows], :, :], x[rows, :, :])

    each thread would go through the whole axis in the middle, which has threads of its
    own in the reference config. And in ::

        for rows, cols in hl.tile([x.size(1), x.size(2)]):
            row = ids[rows]
            for planes in hl.tile(x.size(0)):
                hl.atomic_add(table, [planes, row, cols], x[planes, rows, cols])

    a thread would go through the planes for one element of ``cols`` after another, and add
    them one by one. A slice in place of ``cols`` is a loop around that one, too. So the
    last axis is in the innermost loop."""
    tiled = env.config_spec.block_sizes.valid_block_ids()
    nests = [
        path for path in tile_loop_paths(device_ir, device_ir.graphs) if len(path) > 1
    ]
    return all(
        {
            block
            for block in map(env.get_block_id, node.meta["val"].shape)
            if block is not None
        }
        <= {*tiled, add.columns}
        and all(add.columns in path[-1] for path in nests)
        for node, add in adds.items()
    )


def _has_rows_first(device_ir: DeviceIR, add: _Add) -> bool:
    """Whether the block's tile has the looked-up rows ahead of the values' last axis::

        for rows, cols in hl.tile([x.size(0), x.size(1)]):
            hl.atomic_add(table, [ids[rows], cols], x[rows, cols])

    Here a warp of the reference config adds one element to each of 32 rows, as its threads
    count the first axis of the tile. With ``cols`` first or as a slice they count ``cols``,
    and the warp adds neighbors of one row already. A type of 4 or 8 bytes gains less from
    this layout then, and hardly anything where many rows go to a few rows of the table.
    60,000 rows of 500 columns of fp32 into 2,000, in us on a B200::

                                      rows first  columns first  this layout
        random ids                           203            109           32
        ids of 16 rows, 60% of one         14281            457          566

    Nor does an inner loop over ``cols`` count, though many of those would gain. The unroll
    can't move the loads of ``x`` out of that loop, so a thread waits for the values of one
    row after another: 60,000 rows of 12 columns of fp64 take 10.8 us in this layout on a
    B200, and 6.7 in the reference config.

    bf16 and fp16 gain in any of these forms, as their packets replace loops that swap
    (``_is_one_add``)."""
    paths = tile_loop_paths(device_ir, device_ir.graphs)
    if len(paths) != 1 or len(paths[0]) != 1:
        return False
    ((tile,),) = paths
    # (In ``table[ids[rows], others[:, :], cols]`` with one row of ``others`` the second
    # slice is looked up, too, and no tile.)
    return add.columns in tile and add.rows.issubset(tile[: tile.index(add.columns)])


def _blocks_of_the_launch(spec: ConfigSpec, layout: dict[str, object]) -> int:
    """How many blocks one loop nest launches with the tiles of ``layout``."""
    sizes = cast("list[int]", layout["block_sizes"])
    tiles = {
        block.block_id: -(-block.size_hint // size)
        for block, size in zip(spec.block_sizes, sizes, strict=True)
    }
    assert spec.kernel_grid_fact is not None
    (root,) = spec.kernel_grid_fact.roots
    return math.prod(tiles[block] for block in root.block_ids)


def _adds_alike_in_any_tile(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether the kernel writes nothing but relaxed adds, and another tile changes no
    more than their order.

    - Each add names the element of every tile. ::

          for rows, cols in hl.tile([x.size(0), x.size(1)]):
              hl.atomic_add(table, [ids[rows], 0], x[rows, 0])

      adds a row once for each tile of ``cols``.
    - No loop carries a value from one tile to the next, as in ``n = n + 1``.
    - The values are the same in any tile (``same_in_any_tile``), and no index is divided
      (``divides_an_index``).
    - The packets are where the trace has them (``addresses_are_traced``,
      ``accesses_traced_tensors``).

    Asked with ``env`` and the host function current."""
    # The heuristics are imported while ``device_ir`` still is.
    from ....device_ir_analysis import _lane_block_ids
    from ....device_ir_analysis import _placeholder_resolver
    from ....device_ir_analysis import _relied_block_ids

    spec = env.config_spec
    host = device_ir.host_function
    assert host is not None
    tiles = {*spec.block_sizes.valid_block_ids()}
    grid = spec.kernel_grid_fact
    if (
        grid is None
        or len(grid.roots) != 1
        or len(spec.cute_tile_loop_paths) != 1
        or {block for loop in spec.cute_tile_loop_paths[0] for block in loop} != tiles
        or spec.reduced_block_ids()
        or cute_env_state(env).tiles_held_by_tracing
    ):
        return False
    resolve = _placeholder_resolver(device_ir)
    judged: set[torch.fx.Node] = set()
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.op == "output":
                if any(
                    isinstance(leaf, torch.fx.Node)
                    for leaf in pytree.tree_leaves(node.args)
                ):
                    return False
            elif plain_relaxed_atomic_add(node):
                target, index = node.args[:2]
                assert isinstance(target, torch.fx.Node)
                assert isinstance(index, (list, tuple))
                table = target.meta["val"]
                subscripts = [
                    resolve(part) if isinstance(part, torch.fx.Node) else part
                    for _dim, part in dim_subscripts(table.ndim, index)
                ]
                named = {
                    block for part in subscripts for block in _lane_block_ids(env, part)
                }
                if not tiles <= named or _relied_block_ids(
                    env, node, table, index, subscripts
                ):
                    return False
                judged.add(node)
            elif node.target in _LOOPS_AND_SIZES:
                judged.add(node)
            elif node.op == "call_function" and is_impure_node(node):
                return False
    return (
        same_in_any_tile(env, device_ir, host, judged=judged)
        and not divides_an_index(device_ir)
        and addresses_are_traced(env, device_ir, views=True)
        and accesses_traced_tensors(device_ir)
    )
