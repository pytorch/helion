"""Seed one row per threadgroup for multi-axis row grids that re-read rows.

``MetalRowReductionHeuristic`` plans rows on a one-axis grid.  Inductor gives a
reduction that keeps several dimensions, a softmax over the last axis of an
attention-shaped tensor for one, a grid with an axis per kept dimension, and
its passes (the maximum, the sum of exponentials, the output) re-read every
row.  Such a kernel got no row seed, so the search started from a generic
tile that keeps several rows in flight and reads each pass from memory.

The seed puts every grid axis at one row per program, so the later passes
find the row in cache, and each pass across the whole row in one tile: ``T``
threads (256, then 512), each taking ``width / T`` lanes.  A small kept axis
(at most 16 elements) that a large access walks with unit stride while the
row does not, an input laid out transposed to the row, instead goes whole to
every program as private lanes (padded to a power of two), so each thread
reads that input contiguously while the row axis keeps the others coalesced.
Search-only: defaults are unchanged.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ..._utils import next_power_of_2
from ...runtime.config import Config
from ..autotuner_heuristics.registry import AutotunerHeuristic
from ..inductor_lowering import ReductionLowering
from ._constants import SIMD_WIDTH
from .backend import indexed_reduction_blocks
from .loop_counter import steps_fit_int
from .row_reduction_heuristic import _pass_loop_count
from .row_reduction_heuristic import _reduces_pass_after_loop
from .strided_reduction_heuristic import _access_strides

if TYPE_CHECKING:
    from ...autotuner.config_spec import BlockSizeSpec
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR

#: Threads across the row, in seed order.  1024 threads with eight private
#: lanes each ran 3x slower than 256 on ``amax_sum_979a``.
_THREADS = (256, 512)
#: Lanes per thread: the private axis's times the row's.
_MAX_LANES = 64
#: The widest kept axis given whole to each program.
_MAX_PRIVATE = 16
#: Programs a seed needs, one threadgroup each, to occupy the GPU.
_MIN_PROGRAMS = 64


class MetalGridRowReductionHeuristic(AutotunerHeuristic):
    """One row per threadgroup for multi-axis row grids whose passes re-read
    the row."""

    name = "metal_grid_row_reduction"
    backend = "metal"

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(cls.get_seed_configs(env, device_ir))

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
        spec = env.config_spec
        if (
            spec.matmul_facts
            or spec.reduction_loops
            # Metal keeps no private lanes for an argmax-style reduction.
            or indexed_reduction_blocks(device_ir)
        ):
            return []
        plan = _grid_row_plan(device_ir)
        if plan is None:
            return []
        grid_ids, pass_ids, extent = plan
        blocks = {item.block_id: item for item in spec.block_sizes}
        reduced = _reduced_blocks(device_ir)
        if (
            set(blocks) != {*grid_ids, *pass_ids}
            # A row reduction whose passes re-read the row.
            or not reduced & set(pass_ids)
            or _pass_loop_count(device_ir, pass_ids) < 2
            # A pass reduced after its loop takes one element per thread.
            or _reduces_pass_after_loop(device_ir, pass_ids)
        ):
            return []
        accesses = _access_strides(env, device_ir)
        if not accesses:
            return []
        largest = max(numel for numel, _strides in accesses)
        if not any(
            8 * numel >= largest and any(strides.get(b) == 1 for b in pass_ids)
            for numel, strides in accesses
        ):
            return []  # threads along the row would coalesce no large access
        private = _private_axis(accesses, grid_ids, pass_ids, blocks)
        if private in reduced:
            # Inside a pass, Metal cannot combine the grid's private lanes.
            private = None
        rows = {
            b: next_power_of_2(blocks[b].size_hint) if b == private else 1
            for b in grid_ids
        }
        programs = math.prod(-(-blocks[b].size_hint // rows[b]) for b in grid_ids)
        width = next_power_of_2(extent)
        if (
            programs < _MIN_PROGRAMS
            or not all(
                (f := blocks[b]._fragment(spec)).low <= size <= f.high
                for b, size in [*rows.items(), *((b, width) for b in pass_ids)]
            )
            # A pass loop's counter is a signed int: no step past INT_MAX.
            or not steps_fit_int(device_ir, dict.fromkeys(pass_ids, width))
        ):
            return []
        private_lanes = rows[private] if private is not None else 1
        seeds = []
        for threads in _THREADS:
            lanes = width // threads
            if lanes < 1 or lanes * private_lanes > _MAX_LANES:
                continue
            block_sizes = {**rows, **dict.fromkeys(pass_ids, width)}
            num_threads = {
                **dict.fromkeys(grid_ids, 1),
                **dict.fromkeys(pass_ids, threads),
            }
            seeds.append(
                Config(
                    block_sizes=[block_sizes[i.block_id] for i in spec.block_sizes],
                    num_threads=[num_threads[i.block_id] for i in spec.num_threads],
                    num_warps=threads // SIMD_WIDTH,
                )
            )
        return seeds


def _grid_row_plan(
    device_ir: DeviceIR,
) -> tuple[tuple[int, ...], tuple[int, ...], int] | None:
    """A grid of two or more axes whose every other graph is a ``for`` loop
    over one block directly under the grid, all over the same static bounds:
    the grid's block ids, the pass block ids and their extent."""
    # Imported here: device_ir imports the backends while it is initialized.
    from ...language import _tracing_ops
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import ReductionLoopGraphInfo
    from ..device_ir import RootGraphInfo
    from ..device_ir import control_flow_parent_entries
    from ..device_ir import device_loop_bounds

    if len(device_ir.grid_block_ids) != 1 or len(device_ir.grid_block_ids[0]) < 2:
        return None
    grid_ids = tuple(device_ir.grid_block_ids[0])
    infos = {info.graph: info for info in device_ir.graphs}
    parents = {
        child: entry[0]
        for child, entry in control_flow_parent_entries(device_ir.graphs).items()
    }
    pass_ids: dict[int, None] = {}
    spans: set[tuple[int, int]] = set()
    for info in device_ir.graphs:
        if isinstance(info, (RootGraphInfo, ReductionLoopGraphInfo)):
            continue  # the grid body, and its rolled copies
        parent = parents.get(info.graph_id)
        if (
            not isinstance(info, ForLoopGraphInfo)
            or len(info.block_ids) != 1
            or parent is None
            or parent.target is not _tracing_ops._for_loop
            or not isinstance(infos.get(parent.graph), RootGraphInfo)
        ):
            return None  # a nested loop, a branch or a helper graph
        (block,) = info.block_ids
        bounds = device_loop_bounds(info, parents, block)
        if bounds is None:
            return None
        begin, end = bounds
        if not isinstance(begin, int) or not isinstance(end, int):
            return None
        pass_ids[block] = None
        spans.add((begin, end))
    if not pass_ids or set(pass_ids) & set(grid_ids) or len(spans) != 1:
        return None
    ((begin, end),) = spans
    if end <= begin:
        return None
    return grid_ids, tuple(pass_ids), end - begin


def _reduced_blocks(device_ir: DeviceIR) -> set[int]:
    """The blocks the kernel's reductions run over."""
    return {
        lowering.block_index
        for info in device_ir.graphs
        for node in info.graph.nodes
        if isinstance(lowering := node.meta.get("lowering"), ReductionLowering)
    }


def _private_axis(
    accesses: list[tuple[int, dict[int, int]]],
    grid_ids: tuple[int, ...],
    pass_ids: tuple[int, ...],
    blocks: dict[int, BlockSizeSpec],
) -> int | None:
    """The one small grid axis that a large access walks with unit stride
    while the row walks it strided, or None."""
    largest = max(numel for numel, _strides in accesses)
    found: set[int] = set()
    for numel, strides in accesses:
        if 8 * numel < largest or any(strides.get(b) == 1 for b in pass_ids):
            continue
        unit = [b for b in grid_ids if strides.get(b) == 1]
        if len(unit) == 1 and blocks[unit[0]].size_hint <= _MAX_PRIVATE:
            found.add(unit[0])
    return found.pop() if len(found) == 1 else None
