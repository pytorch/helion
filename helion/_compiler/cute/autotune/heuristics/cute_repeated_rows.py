"""Copies of a row on one thread, for a nest of tiles that stores rows several times.

``x.expand(24, *x.shape)`` that is written out, or a row that every head of a batch gets::

    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = table[ids[y], x].expand(z, y, x)

No load has ``z`` in its index.  The seeds of pointwise kernels
(``CutePointwiseVecHeuristic``) give such a loop 16 rows of one copy, and another block
loads them again for the next copy.  Here each thread stores ``COPIES`` copies of one
packet::

    # tiles [8, 1, 512], threads [1, 1, 64] for 384 columns of bf16
    for lane_0 in range(8):
        p = load8(table[row, tile_x + 8 * thread_idx()[0]])
        store8(out[tile_z + lane_0, tile_y, tile_x + 8 * thread_idx()[0]], p)

The threads are along the row alone, which the block holds whole.  A row for more than ``NT``
threads gets no such seed: six of them ran at 0.83x to 1.09x the speed of what the older seeds
lead to (GB300).  helion.inductor makes one long row of a table that no index picks rows from,
``[24, 6000 * 1024]``.

The fastest of the other seeds, and this one, us (B200, the L2 flushed):

    ==============================================  ==============  =======
    copies and rows                                 us              speedup
    ==============================================  ==============  =======
    20 of 10000 of 512 fp16, at an index            57.4 -> 38.7    1.48x
    96 of 1500 of 300 bf16, at an index             43.1 -> 22.6    1.90x
    16 of 16384 of 640 fp32, at an index            141 -> 113      1.25x
    40 of 5000 of 512 bf16                          69.6 -> 38.5    1.81x
    20000 rows, 16 of each, of 320 bf16             82.4 -> 43.1    1.91x
    16 of 10000 of 512 bf16, scaled by another row  39.0 -> 36.8    1.06x
    ==============================================  ==============  =======

Rows for fewer than 32 threads are slower in this layout than in the older ones.  Rows that
are stored fewer than eight times would need a layout of their own.  Some more kinds get no
such seed.  Against the best older start config, on a GB300, they run in this layout at

* 0.88x to 0.99x: copies of one row in two axes, ``[z, x]``, of which the older seeds put 16
  in a block too.  (With a third axis of more than one element, ``[z, y, x]``, they get the
  seed.  It gains in some large outputs, up to 1.80x, and runs at 0.95x to 1.00x in others.)
* 0.92x to 1.12x: a second store
* 0.54x to 1.12x: rows that take no packets by their type (``uint8``), a stride,
  ``x.index * 2``, or as they begin between two packets

An index tensor along the row takes no packets either.  This layout gained at the four shapes
tried (1.10x to 1.21x), but such rows would need a rule of their own.  Rows of one number, as
zeros, get no seed.  As for the seeds of plain tiles (``cute_tile_packets``), no lane may meet
what another one stores (``lanes_may_meet``), and every launch has the tensors where the trace
has them, modulo a packet (``addresses_are_traced``).

One seed behind every other family (``postprocess_seed_configs``), for a kernel that has another
one, and one of those that a search times first (``autotuner_lead_seeds``), as a search does not
always time all seeds.  The older seeds stay in the list, and the code of a config does not change.
The kernel runs it without a search, where it would run the first seed of pointwise kernels
(``CutePointwiseVecHeuristic.should_promote``).  That one took 1.0x to 5.5x as long at 14 shapes on
a GB300, 214 us instead of 38.9 for 24 copies of 12288 rows of 384 bf16.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import torch

from ....._utils import next_power_of_2
from .....language import memory_ops
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....utils import dim_subscripts
from ...analysis.broadcast_axis import explicitly_replicated_axis
from ...analysis.match_common import node_tensor
from ...emitters.lane_packets import _CUTE_VECTOR_DTYPES
from ...emitters.lane_packets import _cute_is_unroll_dtype
from ...flat_gather_lane import _block_id_of_size
from ...flat_gather_lane import _packet_layout_aligned
from ...flat_gather_lane import _scalar
from ...reduction_lanes import WARP_THREADS
from .cute import CutePointwiseVecHeuristic
from .cute import _seq_config_list
from .cute_fallback_tile import nest_extents
from .cute_nest_storage import addresses_are_traced
from .cute_nest_storage import block_dims
from .cute_nest_storage import is_block_size
from .cute_nest_storage import lanes_may_meet

if TYPE_CHECKING:
    import sympy

    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


def _has_dim(env: CompileEnvironment, node: torch.fx.Node, axis: int) -> bool:
    """Whether the value of ``node`` has a dim for the tile ``axis``."""
    symbol = cast("sympy.Expr", env.block_sizes[axis].var._sympy_())
    return block_dims(node.meta.get("val"), symbol, None) > 0


def _repeats(env: CompileEnvironment, store: torch.fx.Node, axis: int) -> bool:
    """Whether ``store`` writes the same for each element of the tile ``axis``: its value
    has no dim of the tile's size, as ``rows.reshape([y, 1, x])``, or that comes from an
    ``expand``."""
    symbol = cast("sympy.Expr", env.block_sizes[axis].var._sympy_())
    value = store.args[2]
    # (A store can take a number, as ``x.begin``.)
    if not isinstance(value, torch.fx.Node) or (made := node_tensor(value)) is None:
        return False
    dims = [
        dim for dim, size in enumerate(made.shape) if is_block_size(size, symbol, None)
    ]
    return all(explicitly_replicated_axis(value, dim) for dim in dims)


def _in_packets(
    env: CompileEnvironment, access: torch.fx.Node, axis: int, width: int
) -> bool:
    """Whether the threads along the tile ``axis`` can move ``width`` elements at once at
    ``access``, by its place: the tile itself, no index tensor, picks consecutive elements,
    and each row begins at a packet.  Asked with the host function current."""
    tensor = node_tensor(access.args[0])
    return tensor is not None and any(
        env.known_equal(tensor.stride(dim), 1)
        # (One element broadcasts along the whole tile.)
        and not env.known_equal(tensor.size(dim), 1)
        and _block_id_of_size(env, _scalar(at)) == axis
        and _packet_layout_aligned(env, tensor, dim, width)
        for dim, at in dim_subscripts(tensor.ndim, cast("list[object]", access.args[1]))
    )


def _type_in_packets(load: torch.fx.Node) -> bool:
    """Whether a load of its type takes packets."""
    tensor = node_tensor(load.args[0])
    return tensor is not None and (
        tensor.dtype in _CUTE_VECTOR_DTYPES or _cute_is_unroll_dtype(tensor.dtype)
    )


class CuteRepeatedRowsHeuristic(AutotunerHeuristic):
    """The seed of the module docstring, for one nest of tiles (``nest_extents``) that is
    pointwise and stores rows of consecutive elements.  A seed family of
    ``postprocess_seed_configs``, not an entry of the ranked registry."""

    name = "cute_repeated_rows"
    backend = "cute"

    # The copies of a row that a thread stores.
    COPIES = 8
    # The bytes that a thread moves at once.
    PACKET_BYTES = 16

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        spec = env.config_spec
        extents = nest_extents(env) if spec.pointwise_facts else None
        # Copies, rows and a row.  (For copies of one row in two axes the older seeds are
        # as fast.)
        if extents is None or sum(size > 1 for size in extents.values()) < 3:
            return None
        order = list(spec.loop_orders[0].block_ids)
        row = order[-1]
        nodes = [node for info in device_ir.graphs for node in info.graph.nodes]
        stores = [node for node in nodes if node.target is memory_ops.store]
        # (One number for a whole row, as zeros, makes no rows.)
        if len(stores) != 1 or _repeats(env, stores[0], row):
            return None
        copied = [
            axis
            for axis in order[:-1]
            if extents[axis] >= cls.COPIES and _repeats(env, stores[0], axis)
        ]
        width = cls.PACKET_BYTES // spec.pointwise_facts[0].storage_itemsize
        if extents[row] % width:
            width //= 2
        tile = next_power_of_2(extents[row])
        if (
            not copied
            or width < 2
            or extents[row] % width
            or not WARP_THREADS <= tile // width <= CutePointwiseVecHeuristic.NT
        ):
            return None
        blocks = dict.fromkeys(order, 1) | {copied[-1]: cls.COPIES, row: tile}
        if not all(
            item.min_size <= blocks[item.block_id] <= item._fragment(spec).high
            for item in spec.block_sizes
        ):
            return None
        loads = [
            node
            for node in nodes
            if node.target is memory_ops.load
            and not memory_ops.is_tile_index_load(node)
            and _has_dim(env, node, row)
        ]
        grid = spec.kernel_grid_fact
        assert grid is not None  # (``nest_extents`` without one.)
        if not all(map(_type_in_packets, loads)) or lanes_may_meet(
            env, device_ir, grid
        ):
            return None
        host_function = device_ir.host_function
        assert host_function is not None  # (``lanes_may_meet`` without one.)
        with host_function:
            if not addresses_are_traced(env, device_ir) or not all(
                _in_packets(env, access, row, width) for access in (*stores, *loads)
            ):
                return None
        spec.seeds_rest_on_addresses = True
        return Config.from_dict(
            {
                "block_sizes": _seq_config_list(spec.block_sizes, blocks),
                "num_threads": _seq_config_list(
                    spec.num_threads, dict.fromkeys(order, 1) | {row: tile // width}
                ),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths, {row: width}
                ),
            }
        )
