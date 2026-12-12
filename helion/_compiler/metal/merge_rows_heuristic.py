"""Seed one row per program for row grids that merge a fixed-step loop's rows.

Each program of such a kernel takes a tile of rows on every grid axis and
walks one loop of fixed steps (a loop whose block is not tuned, such as
``hl.tile(chunks, block_size=1)``), reading each step's value of its rows
whole (a trailing ``:`` dim of ``W`` elements) or as one value a row, and
storing each row's ``W`` elements once after the loop.  Flash decoding's
combine, which merges every query row's partial outputs over the key chunks
(``out[g, r, :] = sum_c w_c * o[c, g, r, :] / sum_c w_c``), is one.

The default tile takes wide row blocks (8 x 4, 8 x 16 and 8 x 32 rows for
decode_attention's combine), which leaves few programs, each carrying many
rows of ``W``: on the M5 Max the combine ran 8 x 4 rows of 128 as one
threadgroup in 12.6 us, and 8 x 16 and 8 x 64 rows in 0.92 and 2.0 ms,
against 2.5, 6.5 and 19.1 us with one row per program, within 9% of the
fastest tile measured at each.

The seed takes every grid axis to one row, and a row's ``W`` elements (padded
to a power of two) across the threadgroup, one a thread, at most 1024.  It
applies where one row per program stays within the occupancy budget
(``grid_budget``), which the autotuner's grid screen times whatever the
work, and to rows of at least one SIMD group.  Search-only: the default is
unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from ..._utils import next_power_of_2
from ...language import memory_ops
from ...language.atomic_ops import ATOMIC_OPS
from ..autotuner_heuristics.registry import AutotunerHeuristic
from ..autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
from ..utils import is_full_slice
from . import grid_budget
from ._constants import MAX_THREADS_PER_THREADGROUP
from ._constants import SIMD_WIDTH
from .block_seeds import block_seeds

if TYPE_CHECKING:
    from ...runtime.config import Config
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR


class MetalMergeRowsHeuristic(AutotunerHeuristic):
    """One row per program for a row grid that merges a fixed-step loop."""

    name = "metal_merge_rows"
    backend = "metal"
    # Whether one row per program fits the budget depends on the core count.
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
        from ..device_ir import memory_op_slots

        spec = env.config_spec
        fact = spec.reduction_kernel_fact
        if (
            not env.settings.static_shapes
            or spec.matmul_facts
            or spec.reduction_loops
            or (fact is not None and fact.reductions)
            or len(device_ir.root_ids) != 1
            or len(device_ir.grid_block_ids) != 1
            # The root and its one loop.
            or len(device_ir.graphs) != 2
        ):
            return None
        grid = tuple(device_ir.grid_block_ids[0])
        if not grid or set(spec.block_sizes.valid_block_ids()) != set(grid):
            return None
        loops = [
            info for info in device_ir.graphs if isinstance(info, ForLoopGraphInfo)
        ]
        if len(loops) != 1 or not loops[0].block_ids:
            return None
        (loop,) = loops
        steps = set(loop.block_ids)
        if steps & set(grid):
            return None
        (root_id,) = device_ir.root_ids
        entry = control_flow_parent_entries(device_ir.graphs).get(loop.graph_id)
        if entry is None:
            return None
        call = entry[0]
        after_loop = False
        after: set[object] = set()
        for node in call.graph.nodes:
            if node is call:
                after_loop = True
            elif after_loop:
                after.add(node)

        # Loads in the loop read a step's value of the grid's rows: whole
        # (a trailing full ``:``) or one value a row.  Stores after it write
        # each row whole.  Every ``:`` dim is the same contiguous ``W``; no
        # atomics, whose traffic the facts below leave out.
        facts = {op.indexing_index: op for op in spec.memory_op_facts}
        widths: set[int] = set()
        loads = stores = 0
        for graph_id, node, slot in memory_op_slots(
            device_ir.graphs, device_ir.root_ids
        ):
            op = facts.get(slot)
            if node.target in ATOMIC_OPS or op is None:
                return None
            index = node.args[1]
            if not isinstance(index, (list, tuple)) or not index:
                return None
            # The facts leave integer subscripts out.
            ids = op.subscript_block_ids
            whole = is_full_slice(index[-1])
            if len(ids) != sum(not isinstance(i, int) for i in index) or (
                whole and ids[-1] is not None
            ):
                return None
            axes = ids[:-1] if whole else ids
            if None in axes or op.row_gather is not None or op.gather_numel is not None:
                return None
            if whole:
                if op.subscript_strides[-1] != 1:
                    return None
                widths.add(op.subscript_extents[-1])
            if node.target is memory_ops.store:
                if (
                    graph_id != root_id
                    or node not in after
                    or not whole
                    or set(axes) != set(grid)
                ):
                    return None
                stores += 1
            elif (
                node.target is not memory_ops.load
                or graph_id != loop.graph_id
                or not set(grid) <= set(axes) <= set(grid) | steps
            ):
                return None
            else:
                loads += 1
        if not loads or not stores or len(widths) != 1:
            return None
        (width,) = widths
        if width < SIMD_WIDTH:
            return None
        rows = 1
        for block_id in grid:
            rows *= spec.block_sizes.block_id_lookup(block_id).size_hint
        if grid_budget.gpu_cores() < 1 or rows > grid_budget.occupancy_budget():
            return None
        threads = min(MAX_THREADS_PER_THREADGROUP, next_power_of_2(width))
        seeds = block_seeds(
            spec,
            [(dict.fromkeys(grid, 1), {"num_warps": threads // SIMD_WIDTH})],
        )
        return seeds[0] if seeds else None
