"""Seed a one-row step for row blocks that sum their rows into carries.

Each program of such a kernel takes a block of rows, its grid tile (often an
``hl.register_block_size``), and walks that block's own rows in an inner tile
loop, from the tile's begin to its end, summing them into a loop-carried row
(``acc += f(x[rows, :]).sum(0)``) that it stores once after the loop: a
column reduction split over the programs, whose partials the host then sums.
LayerNorm's and RMSNorm's backward kernels compute their weight gradients
this way.

Such a kernel runs fastest stepping one row at a time (an inner block of 1)
over one wave of programs.  A one-row step adds each thread's columns of the
row straight into its carry.  A wider step first sums its rows, a strict FP32
sum that one thread keeps alone and so carries a Neumaier error term beside
every add (``deferred_reduction.compensate_private_sums``): on the M5 Max,
LayerNorm's backward ran 1.3x slower at 4-row steps and 1.5x at 2-row steps
than at one row.  One wave, at most one program per GPU core, runs no tail
wave and leaves the host few partials to sum.  The search starts from the
default, 32-row blocks walked 32 rows a step, and moves a block size at most
fourfold per step, so it reaches one-row steps only through the slow 4- and
2-row steps: quick searches of LayerNorm's backward over 4096 rows of 9216 to
15872 columns settled on 16- or 8-row steps, 1.2-1.5x slower than the seed.

The seed takes the inner block to 1, the row block to the smallest power of
two that launches at most one program per GPU core (or the nearest size its
range allows), and the row's columns across one threadgroup of up to 1024
threads.  Search-only: the default is unchanged, and so is the lowering of
a one-row step, which adds each row's terms into the carry with the plain
FP32 adds the kernel's loop writes, without the error term that a wider
step's compensated fold keeps.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import cast

import torch

from ..._utils import next_power_of_2
from ...autotuner.config_spec import ReductionCategory
from ...language._tracing_ops import _for_loop
from ...language._tracing_ops import _phi
from ...language.tile_ops import tile_begin
from ...language.tile_ops import tile_end
from ..autotuner_heuristics.registry import AutotunerHeuristic
from ..autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
from ..inductor_lowering import ReductionLowering
from . import grid_budget
from ._constants import MAX_THREADS_PER_THREADGROUP
from ._constants import SIMD_WIDTH
from .block_seeds import block_seeds

if TYPE_CHECKING:
    from ...autotuner.config_spec import LiveTile
    from ...runtime.config import Config
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR
    from ..device_ir import ForLoopGraphInfo


class MetalRowCarryHeuristic(AutotunerHeuristic):
    """One row a step over one wave of programs, for a row block whose rows
    sum into a carried row."""

    name = "metal_row_carry"
    backend = "metal"
    # The row block depends on the GPU's core count.
    CACHE_SPECIALIZATION_FACTS: ClassVar[
        frozenset[CompilerHeuristicSpecializationFact]
    ] = frozenset({"device_num_sm"})

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls.get_seed_config(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        # ``device_ir`` imports ``helion.Config``, not yet defined when
        # ``runtime.kernel`` imports the heuristic registry.
        from ..device_ir import ForLoopGraphInfo
        from ..device_ir import control_flow_parent_entries

        spec = env.config_spec
        fact = spec.reduction_kernel_fact
        if (
            not env.settings.static_shapes
            or fact is None
            or spec.matmul_facts
            or spec.reduction_loops
            or len(device_ir.root_ids) != 1
            or len(device_ir.grid_block_ids) != 1
            or len(device_ir.grid_block_ids[0]) != 1
            # The root and its one loop: no branch whose graph could reduce
            # over the walked rows unseen below.
            or len(device_ir.graphs) != 2
        ):
            return None
        (outer,) = device_ir.grid_block_ids[0]
        loops = [
            info for info in device_ir.graphs if isinstance(info, ForLoopGraphInfo)
        ]
        if len(loops) != 1 or len(loops[0].block_ids) != 1:
            return None
        (loop,) = loops
        (inner,) = loop.block_ids
        if set(spec.block_sizes.valid_block_ids()) != {outer, inner}:
            return None

        # The loop sits in the root and walks the row block's own rows.
        (root,) = (
            info for info in device_ir.graphs if info.graph_id == device_ir.root_ids[0]
        )
        entry = control_flow_parent_entries(device_ir.graphs).get(loop.graph_id)
        if entry is None:
            return None
        call = entry[0]
        if call.graph is not root.graph or call.target is not _for_loop:
            return None
        begins, ends = call.args[1:3]

        row_block = env.block_sizes[outer].symbol()

        def edge_of_row_block(edges: object, op: object) -> bool:
            if not isinstance(edges, (list, tuple)) or len(edges) != 1:
                return False
            (edge,) = edges
            if not isinstance(edge, torch.fx.Node) or edge.target is not op:
                return False
            (block,) = edge.args
            value = block.meta.get("val") if isinstance(block, torch.fx.Node) else None
            return isinstance(value, torch.SymInt) and value._sympy_() == row_block

        if not (
            edge_of_row_block(begins, tile_begin) and edge_of_row_block(ends, tile_end)
        ):
            return None

        # Inside it, only sums reduce over the walked rows, each leaving a
        # row (a block of columns, which the seed spreads over the threads),
        # and the loop carries a row that one of them feeds.
        if not any(
            reduction.category == ReductionCategory.USER_TILE
            and reduction.block_id == inner
            and reduction.graph_id == loop.graph_id
            for reduction in fact.reductions
        ):
            return None
        reductions = {
            node: lowering
            for node in loop.graph.nodes
            if isinstance(lowering := node.meta.get("lowering"), ReductionLowering)
            and lowering.block_index == inner
        }
        if not reductions or any(
            lowering.reduction_type != "sum" for lowering in reductions.values()
        ):
            return None
        sums = set(reductions)
        if not any(
            isinstance(value := carried.meta.get("val"), torch.Tensor)
            and value.ndim == 1
            and not sums.isdisjoint(_ancestors(carried))
            for carried in _carried(call, loop)
        ):
            return None
        widths = {
            _width(env, operand.output_tile)
            for operand in fact.reduction_operands
            if operand.graph_id == loop.graph_id and operand.block_id == inner
        }
        if len(widths) != 1:
            return None
        (width,) = widths
        rows = spec.block_sizes.block_id_lookup(outer).size_hint
        if width is None or rows < 2:
            return None

        cores = grid_budget.gpu_cores()
        if cores < 1:
            return None
        outer_fragment = spec.block_sizes.block_id_lookup(outer)._fragment(spec)
        per_program = next_power_of_2(-(-rows // cores))
        per_program = max(outer_fragment.low, min(per_program, outer_fragment.high))
        threads = min(MAX_THREADS_PER_THREADGROUP, next_power_of_2(width))
        seeds = block_seeds(
            spec,
            [
                (
                    {outer: per_program, inner: 1},
                    {"num_warps": max(1, threads // SIMD_WIDTH)},
                )
            ],
        )
        return seeds[0] if seeds else None


def _carried(call: torch.fx.Node, loop: ForLoopGraphInfo) -> list[torch.fx.Node]:
    """The values the body of ``loop`` (run by ``call``) carries from one
    iteration to the next: each output that the ``_phi`` after the loop merges
    with the output's value before the loop and that reads that value, as the
    body receives it.  An output the body overwrites without reading it is
    no carry."""
    (output,) = loop.graph.find_nodes(op="output")
    (results,) = output.args
    if not isinstance(results, (list, tuple)):
        return []
    received = {
        loop.placeholder_to_outer_arg(placeholder): placeholder
        for placeholder in loop.graph.find_nodes(op="placeholder")
    }
    carried: list[torch.fx.Node] = []
    for user in call.users:
        if user.target is not operator.getitem:
            continue
        index = user.args[1]
        if not isinstance(index, int) or not 0 <= index < len(results):
            continue
        result = results[index]
        if not isinstance(result, torch.fx.Node):
            continue
        for phi in user.users:
            if phi.target is not _phi or phi.args[1] is not user:
                continue
            initial = received.get(cast("torch.fx.Node", phi.args[0]))
            if initial is not None and initial in _ancestors(result):
                carried.append(result)
    return carried


def _ancestors(node: torch.fx.Node) -> set[torch.fx.Node]:
    """``node`` and every node it reads, directly or not."""
    seen: set[torch.fx.Node] = set()
    todo = [node]
    while todo:
        item = todo.pop()
        if item not in seen:
            seen.add(item)
            todo.extend(item.all_input_nodes)
    return seen


def _width(env: CompileEnvironment, row: LiveTile | None) -> int | None:
    """The extent of ``row``, a one-dim tile (a block's at this binding, a
    ``:`` dim's padded to a power of two), None for another tile or when
    unknown."""
    if row is None or len(row.dim_block_ids) != 1:
        return None
    (block_id,) = row.dim_block_ids
    if block_id is None:
        (size,) = row.static_dims
        return size if size is not None and size > 0 else None
    size = env.block_sizes[block_id].size
    if isinstance(size, int):
        return size
    if not isinstance(size, torch.SymInt):
        return None
    hint = env.size_hint(size)
    return hint if hint > 0 else None
