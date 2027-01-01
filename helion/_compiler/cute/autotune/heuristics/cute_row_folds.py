"""Whether a loop over whole rows computes the same in any tile of them.

Role: analysis (a pure function of the device IR), for the config that such a kernel runs
without a search (``cute_lane_carry_rows.unsearched_row_defaults``)."""

from __future__ import annotations

import contextlib
import operator
from typing import TYPE_CHECKING

import torch

from .....language import _tracing_ops
from .....language.atomic_ops import plain_relaxed_atomic_add
from .....language.memory_ops import store as language_store
from ....inductor_lowering import ReductionLowering
from ....unflattened_loops import block_size_value_block_ids
from ...cute_reshape import kernel_may_rebind_block_ids
from ...reduction_lanes import WARP_THREADS
from ...state import cute_env_state
from .cute_launch_bounds import keeps_places
from .cute_nest_storage import accessed_place
from .cute_nest_storage import block_dims
from .cute_nest_storage import is_block_size
from .cute_nest_storage import lanes_may_meet

if TYPE_CHECKING:
    from collections.abc import Collection

    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR
    from ....device_ir import GraphInfo
    from ....host_function import HostFunction

_SIZES = frozenset({torch.ops.aten.sym_size.int, torch.ops.aten.sym_size.default})
# What the loop may do besides ``keeps_places``, its reductions and its atomic adds.
_LOOP_OPS = _SIZES | frozenset(
    {
        operator.getitem,
        _tracing_ops._for_loop,
        _tracing_ops._mask_to,
        _tracing_ops._new_var,
        _tracing_ops._phi,
        # (The division alone: the sum is a node of its own.)
        torch.ops.aten.mean.dim,
    }
)
# How the loop adds the reduction of a tile to a value that it carries.
_ADD = torch.ops.aten.add.Tensor
_FOLDS = {
    _ADD: torch.ops.aten.sum.dim_IntList,
    torch.ops.aten.maximum.default: torch.ops.aten.amax.default,
    torch.ops.aten.minimum.default: torch.ops.aten.amin.default,
}


def same_rows_in_any_tile(
    env: CompileEnvironment, device_ir: DeviceIR, host: HostFunction
) -> bool:
    """Whether a kernel of one device loop under a grid tile, such as::

        for t_s in hl.tile(splits):
            acc = hl.zeros([t_s, hidden])
            for t_r in hl.tile(rows):
                row = x[t_s, t_r, :]
                out[t_s, t_r, :] = row - torch.sum(row, -1, keepdim=True)
                acc = acc + torch.sum(row, 1)
            part[t_s, :] = acc

    computes the same in another tile, but for the order of its sums. It does not if

    - the loop carries anything else, or reads it: ``acc * 0.5 + torch.sum(row, 1)`` is
      halved once for each tile, and ``row + acc`` has what the tiles before have added,
    - a write in the loop does not name the row: ``hl.atomic_add(count, [t_s], 1.0)``
      counts the tiles, and ``last[t_s, :] = torch.sum(row, 1)`` keeps the last one's sum,
    - one row may load or store what another one stores,
    - rows of 32 columns are summed or multiplied in 16 bits, which may round more often,
    - two tiles cross: ``x[t_s, t_r, :] + y[t_r, t_s, :]`` adds ``y[j, i, :]`` to ``x[i,
      j, :]`` in tiles of one element, and ``y[i, j, :]`` in one of all."""
    from ....device_ir import ForLoopGraphInfo

    spec = env.config_spec
    grid = spec.kernel_grid_fact
    loops = [info for info in device_ir.graphs if isinstance(info, ForLoopGraphInfo)]
    if grid is None or len(loops) != 1:
        return False
    (loop,) = loops
    folds = _folds(loop, device_ir)
    if (
        folds is None
        # ``tile_r.block_size > 2`` is a number in the graph, as it is for the size that
        # the trace assumes.
        or cute_env_state(env).tiles_held_by_tracing
        or any(fact.relied_block_ids for fact in spec.memory_op_facts)
        or lanes_may_meet(env, device_ir, grid, adds_meet=False)
    ):
        return False
    tiles = {*spec.block_sizes.valid_block_ids()}

    def keeps_rows(info: GraphInfo, node: torch.fx.Node) -> bool:
        lowering = node.meta.get("lowering")
        if isinstance(lowering, ReductionLowering):
            # Of a tile for the sum that the loop carries, or along a row.
            return node in folds or (
                lowering.block_index not in tiles and not _adds_16_bits(env, node)
            )
        adds = plain_relaxed_atomic_add(node) and not node.users
        if adds or node.target is language_store:
            around = tiles if info is loop else tiles - {*loop.block_ids}
            return _names_once(env, node, around)
        return node.target in _LOOP_OPS or keeps_places(env, node)

    environment = contextlib.nullcontext() if env.has_current() else env
    with environment, host:
        return (
            all(
                keeps_rows(info, node)
                for info in device_ir.graphs
                for node in info.graph.nodes
                if node.op == "call_function"
            )
            and not block_size_value_block_ids(device_ir.graphs)
            and not kernel_may_rebind_block_ids(device_ir.graphs)
        )


def _adds_16_bits(env: CompileEnvironment, reduction: torch.fx.Node) -> bool:
    """Whether the 32 threads of a warp may add (or multiply) the 16-bit values of a row
    themselves, as they do where each has one of them. That can round up to five times: 541
    as a sum in bf16 can be 544 then. In the default config a thread adds several values in
    fp32, and the sum is rounded once, to 540."""
    lowering = reduction.meta["lowering"]
    dtype = reduction.meta["val"].dtype
    return (
        lowering.reduction_type not in ("max", "min")
        and dtype.is_floating_point
        and dtype.itemsize * 8 < 32
        and env.known_equal(env.block_sizes[lowering.block_index].size, WARP_THREADS)
    )


def _names_once(
    env: CompileEnvironment, write: torch.fx.Node, tiles: Collection[int]
) -> bool:
    """Whether the place of a store or an atomic add names each of ``tiles`` once: by its
    index, or by one dim of an index tensor. Two dims pair other elements in another tile,
    as in ``[t_r, i[t_s, t_r]]``, and so can two index tensors whatever they name:
    ``[i[None, t_s], j[None, t_r]]`` is a diagonal."""
    _tensor, index = accessed_place(write)

    def dims(at: object, block_id: int) -> int:
        symbol = env.block_sizes[block_id].symbol()
        if isinstance(at, torch.SymInt):
            return int(is_block_size(at, symbol, None))
        return block_dims(at, symbol, None)

    return sum(isinstance(at, torch.Tensor) for at in index) <= 1 and all(
        sum(dims(at, block_id) for at in index) == 1 for block_id in tiles
    )


def _folds(loop: GraphInfo, device_ir: DeviceIR) -> set[torch.fx.Node] | None:
    """The reductions of a tile that the loop only adds to values that it carries, or None
    if it carries any other value, or reads one.

    A reduction has the type of the carried value, as it can wrap in a larger tile if it
    has fewer bits, and lose its order if it has more. A sum has at least 32 bits. In bf16
    the loop rounds once for each tile: 1000 rows of ones end at 256 where each is added
    alone, and at 1000 in tiles of 32."""
    # The heuristics are imported while ``device_ir`` still is.
    from ....device_ir import ForLoopGraphInfo
    from ...carried_fold import Refusal
    from ...carried_fold import carried_arguments_of
    from ...carried_fold import loop_call_sites

    assert isinstance(loop, ForLoopGraphInfo)
    (output,) = loop.graph.find_nodes(op="output")
    values = output.args[0]
    calls = loop_call_sites(loop, device_ir.graphs)
    if not isinstance(values, (list, tuple)) or len(calls) != 1:
        return None
    carried = carried_arguments_of(calls[0], len(values))
    if isinstance(carried, Refusal):
        return None
    arguments = [*loop.graph.find_nodes(op="placeholder")]
    folds: set[torch.fx.Node] = set()
    for value, position in zip(values, carried, strict=True):
        start = arguments[position]
        before = {start, *(u for u in start.users if u.target is _tracing_ops._new_var)}
        reads = {u for node in before for u in node.users} - before
        if (
            not isinstance(value, torch.fx.Node)
            or value.target not in _FOLDS
            or value.kwargs
            or {*value.users} != {output}
            or {u for u in reads if u.target not in _SIZES} != {value}
        ):
            return None
        fold = value.args[0] if value.args[1] in before else value.args[1]
        if (
            not isinstance(fold, torch.fx.Node)
            or fold.target != _FOLDS[value.target]
            or not {*fold.users} <= {*values}
        ):
            return None
        lowering = fold.meta["lowering"]
        dtypes = {node.meta["val"].dtype for node in (start, fold, value)}
        bits = start.meta["val"].dtype.itemsize * 8
        if (
            # (That of a dim of one element is none.)
            not isinstance(lowering, ReductionLowering)
            or lowering.block_index not in loop.block_ids
            or len(dtypes) != 1
            or (value.target is _ADD and bits < 32)
        ):
            return None
        folds.add(fold)
    return folds
