"""Search seed for a persistent group sum beside a scalar slice epilogue."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...autotuner.config_spec import ReductionCategory
from ...runtime.config import Config
from ..autotuner_heuristics.registry import AutotunerHeuristic
from ._constants import MAX_THREADS_PER_THREADGROUP
from ._constants import SIMD_WIDTH
from .backend import _contracted_reduction_blocks

if TYPE_CHECKING:
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR


class MetalSliceEpilogueHeuristic(AutotunerHeuristic):
    """Give a single contiguous contraction one threadgroup per row.

    A singleton grid tile leaves the physical X axis to the persistent
    reduction. The unrelated slice positions then have a chance to run on
    those same threads after the sum (``slice_epilogue``). Two candidates:
    one SIMD group per row first, whose sum is a barrier-free ``simd_sum``
    and whose threads each take several lanes of the row and of the slice
    loop (on an M4 Pro, a 256-wide RMS norm with rotary halves ran 1.9x
    faster than with 256 threads, half of which the 128-wide slice loop
    left idle), then the whole row on its own threads. These are only
    candidates: the device proof in ``slice_epilogue`` still checks the
    lowered dependencies, alias guards, and actual store intervals before
    redistributing any work.
    """

    name = "metal_slice_epilogue"
    backend = "metal"

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return _threadgroup_width(env, device_ir) is not None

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
        width = _threadgroup_width(env, device_ir)
        if width is None:
            return []
        spec = env.config_spec
        base = spec.autotune_reference_config().config | {
            "block_sizes": [1] * len(spec.block_sizes),
            "reduction_loops": [None] * len(spec.reduction_loops),
        }
        return [
            Config.from_dict(base | {"num_warps": warps})
            for warps in dict.fromkeys((1, width // SIMD_WIDTH))
        ]


def _threadgroup_width(env: CompileEnvironment, device_ir: DeviceIR) -> int | None:
    from ..device_ir import ReductionLoopGraphInfo
    from ..device_ir import RootGraphInfo
    from ..inductor_lowering import ReductionLowering

    spec = env.config_spec
    fact = spec.reduction_kernel_fact
    if (
        not env.settings.static_shapes
        or fact is None
        or len(fact.reductions) != 1
        or fact.non_reduction_loop_block_ids
        or spec.matmul_facts
        or len(device_ir.root_ids) != 1
        or len(device_ir.grid_block_ids) != 1
        or any(
            not isinstance(graph, (RootGraphInfo, ReductionLoopGraphInfo))
            for graph in device_ir.graphs
        )
    ):
        return None
    (reduction,) = fact.reductions
    if (
        reduction.category != ReductionCategory.FULL_SLICE
        or reduction.block_id not in fact.coalescing_sensitive_block_ids
        or _contracted_reduction_blocks(device_ir) != {reduction.block_id}
        or any(item.block_id != reduction.block_id for item in spec.reduction_loops)
    ):
        return None
    reductions = [
        lowering
        for graph in device_ir.graphs
        if isinstance(graph, RootGraphInfo)
        for node in graph.graph.nodes
        if isinstance(lowering := node.meta.get("lowering"), ReductionLowering)
    ]
    if len(reductions) != 1 or reductions[0].buffer.get_reduction_type() != "sum":
        return None
    slices = [
        block
        for block in env.block_sizes
        if block.reduction and block.block_id != reduction.block_id
    ]
    if len(slices) != 1:
        return None
    width = env.block_sizes[reduction.block_id].size
    slice_width = slices[0].size
    if (
        not isinstance(width, int)
        or not isinstance(slice_width, int)
        or not SIMD_WIDTH <= width <= MAX_THREADS_PER_THREADGROUP
        or width & (width - 1)
        or not 1 < slice_width <= width
    ):
        return None
    if set(fact.grid_axis_block_ids) != set(spec.block_sizes.valid_block_ids()) or any(
        not item._fragment(spec).low <= 1 <= item._fragment(spec).high
        for item in spec.block_sizes
    ):
        return None
    return width
