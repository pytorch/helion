"""Whole rows in a block, for a nest of tiles that updates rows of a tensor atomically.

``index_add``, or ``out[ids] += w`` with ``accumulate=True``, adds whole rows::

    for y, x in hl.tile(w.shape):
        hl.atomic_add(out, [ids[y], x], w[y, x])

A kernel with an atomic is not pointwise (``DeviceIRAnalysis.pointwise_fact``), so the
seeds of pointwise kernels are not planted.  What is left is ``cute_tile_vec``, a block
for each row: 8 threads for 32 columns of fp32.  Or, in a nest that no other heuristic
seeds, ``cute_fallback_tile``: 64 threads with two packets each.

Here a block has ``CutePointwiseVecHeuristic.NT`` threads, and each of them updates one
packet::

    # tiles [32, 32], threads [32, 8], loop_orders [[1, 0]]
    row = ids[tile_y + thread_idx()[1]]
    col = tile_x + 4 * thread_idx()[0]
    p = load4(w[tile_y + thread_idx()[1], col])
    red_add4(out[row, col], p)

The threads along the row come first (``loop_orders``), so a warp updates packets side
by side.  In source order its 32 threads are on 32 rows, each on another row of ``out``.

The fastest of the other seeds, and this one, us:

    =============================================  =============  =============
    rows into a table                              B200           GB300
    =============================================  =============  =============
    524288 of 32 fp32                              145 -> 21.3    135 -> 20.6
    262144 of 100 fp32                             142 -> 34.3    137 -> 32.6
    262144 of 72 bf16                              142 -> 18.8    137 -> 18.1
    262144 of 64 fp32, ``atomic_max``              142 -> 44.7    137 -> 41.0
    30000 x 16 of 32 fp32                          34.4 -> 20.0   32.2 -> 21.4
    6000 x 64 of 256 fp32                          176 -> 113     168 -> 107
    32768 of 1000 fp32                             36.6 -> 36.6   34.8 -> 34.8
    131072 of 64 int64                             25.2 -> 28.5   23.2 -> 26.6
    =============================================  =============  =============

One seed, behind every other family (``postprocess_seed_configs``).  The older seeds
stay, and neither the code of a config nor the untuned config changes.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import cast

import torch

from ....._utils import cdiv
from ....._utils import next_power_of_2
from ....._utils import prev_power_of_2
from .....language.atomic_ops import ATOMIC_OPS
from .....language.atomic_ops import plain_relaxed_atomic_add
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....utils import dim_subscripts
from ...analysis.match_common import node_tensor
from ...atomic_ops import _CUTE_VECTOR_ATOMIC_HELPERS
from ...atomic_ops import _CUTE_VECTOR_ATOMIC_MIN_CAPABILITY
from ...flat_gather_lane import _block_id_of_size
from ...flat_gather_lane import _scalar
from ...flat_gather_lane import match_flat_gather_lane
from ...reduction_lanes import WARP_THREADS
from ...thread_budget import MAX_THREAD_BLOCK_DIMS
from .cute import CutePointwiseVecHeuristic
from .cute import _seq_config_list
from .cute_fallback_tile import CuteFallbackTileHeuristic
from .cute_fallback_tile import nest_extents
from .cute_nest_storage import is_block_size
from .cute_nest_storage import lanes_may_reorder

if TYPE_CHECKING:
    import sympy

    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


def _updated_row(env: CompileEnvironment, node: torch.fx.Node) -> int | None:
    """The tile along which an atomic updates consecutive elements: the one that indexes
    the stride-1 dim of its tensor, or whose ``tile.index`` a flat offset ends in, as
    helion.inductor writes the rows of a view (``out[256 * ids[y] + x]``).  The other
    subscripts have to be one value along it."""
    target = node_tensor(node.args[0])
    if target is None:
        return None
    subscripts = dim_subscripts(target.ndim, cast("list[object]", node.args[1]))
    row = None
    for dim, at in subscripts:
        if env.known_equal(target.stride(dim), 1):
            row = _block_id_of_size(env, _scalar(at))
            if row is None:
                lane = match_flat_gather_lane(at, env)
                row = None if lane is None else lane.lane_block_id
        if row is not None:
            break
    if row is None or any(
        # (One tensor can index two dims: ``out[i, i]``.)
        other != dim and _varies_along(env, at, row)
        for other, at in subscripts
    ):
        return None
    return row


def _varies_along(env: CompileEnvironment, subscript: object, axis: int) -> bool:
    """Whether ``subscript`` is the tile ``axis``, or a tensor with a dim for it."""
    if _block_id_of_size(env, _scalar(subscript)) == axis:
        return True
    value = subscript.meta.get("val") if isinstance(subscript, torch.fx.Node) else None
    size = cast("sympy.Expr", env.block_sizes[axis].var._sympy_())
    return isinstance(value, torch.Tensor) and any(
        is_block_size(dim, size, None) for dim in value.shape
    )


def _packet(env: CompileEnvironment, node: torch.fx.Node) -> int:
    """The elements that one thread updates: 16 bytes where the atomic has a packet
    form (``_cute_vector_atomic_site``: from sm_90 on a relaxed add of these dtypes whose
    result nothing reads).  Any other runs an instruction per element, and there 8 bytes
    to a thread beat 16 (64 columns on a B200, int32 adds: 31.2 us against 47.3, fp32
    adds whose result is read: 28.6 against 42.4)."""
    target = node_tensor(node.args[0])
    assert target is not None
    capability = env.config_spec.target_device_capability
    packs = (
        plain_relaxed_atomic_add(node)
        and target.dtype in _CUTE_VECTOR_ATOMIC_HELPERS
        and not node.users
        and capability is not None
        and capability >= _CUTE_VECTOR_ATOMIC_MIN_CAPABILITY
    )
    return (16 if packs else 8) // target.dtype.itemsize


class CuteAtomicRowsHeuristic(AutotunerHeuristic):
    """The seed of the module docstring, for one nest of tiles (``nest_extents``) whose
    atomics all update consecutive elements along the same tile.  A seed family of
    ``postprocess_seed_configs``, not an entry of the ranked registry."""

    name = "cute_atomic_rows"
    backend = "cute"

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        updates = [
            node
            for info in device_ir.graphs
            for node in info.graph.nodes
            if node.op == "call_function" and node.target in ATOMIC_OPS
        ]
        # (A product's sum over k takes the threads that a row leaves.)
        spec = env.config_spec
        extents = nest_extents(env) if updates and not spec.matmul_facts else None
        if extents is None or len(extents) < 2 or 0 in extents.values():
            return None
        row = _updated_row(env, updates[0])
        if (
            row not in extents
            or any(_updated_row(env, node) != row for node in updates)
            # A thread updates the elements of its packet one after another.
            or lanes_may_reorder(env, device_ir)
        ):
            return None
        order = list(spec.loop_orders[0].block_ids)
        outer = [axis for axis in order if axis != row]
        largest = {
            item.block_id: cast("int", item._fragment(spec).high)
            for item in spec.block_sizes
        }
        # A packet divides the row and its tile.
        packets = (_packet(env, node) for node in updates)
        width = math.gcd(extents[row], prev_power_of_2(largest[row]), *packets)
        left = CutePointwiseVecHeuristic.NT
        tile = min(next_power_of_2(extents[row]), left * width, largest[row])
        blocks = dict.fromkeys(order, 1) | {row: tile}
        threads = dict.fromkeys(order, 1) | {row: tile // width}
        left //= threads[row]
        axes = 1
        # The threads that the row leaves take a row each, on the axes next to it.
        for axis in reversed(outer):
            rows = min(left, prev_power_of_2(min(extents[axis], largest[axis])))
            if rows > 1 and axes < len(MAX_THREAD_BLOCK_DIMS):
                blocks[axis] = threads[axis] = rows
                left //= rows
                axes += 1
        ctas = math.prod(cdiv(extents[axis], blocks[axis]) for axis in order)
        if (
            math.prod(threads.values()) < WARP_THREADS
            or ctas > CuteFallbackTileHeuristic.GRID_CTAS
            or any(blocks[item.block_id] < item.min_size for item in spec.block_sizes)
        ):
            return None
        return Config.from_dict(
            {
                "block_sizes": _seq_config_list(spec.block_sizes, blocks),
                "num_threads": _seq_config_list(spec.num_threads, threads),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths, {row: width}
                ),
                # The outer axes as in the source: reversed, 6000 x 64 rows of 256 fp32 take
                # 1.17 times as long on a B200.
                "loop_orders": [[order.index(axis) for axis in (row, *outer)]],
            }
        )
