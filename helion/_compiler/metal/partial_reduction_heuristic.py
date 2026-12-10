"""Search a threaded pass for dense two-axis FP32 partial reductions."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import torch

from ...autotuner.config_spec import ReductionCategory
from ...runtime.config import Config
from ..autotuner_heuristics.registry import AutotunerHeuristic
from ._constants import SIMD_WIDTH
from .backend import threadgroup_budget
from .lane_fold import MAX_LANE_COPIES

if TYPE_CHECKING:
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR


class MetalThreadedPartialReductionHeuristic(AutotunerHeuristic):
    """Keep a dense output tile but spend threads on its repeated reduction.

    Serializing the outer output axis leaves the unit-stride output axis
    and a short reduction tile on threads. For long passes, this exposes
    a group reduction that strict FP32 deferral can compensate, rather than
    folding the entire reduction privately. The tuner decides whether the
    extra lane work pays off; neither default nor reference is promoted.
    """

    name = "metal_threaded_partial_reduction"
    backend = "metal"

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls.get_seed_config(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        from ...language._tracing_ops import _for_loop
        from ...language.memory_ops import store
        from ..device_ir import ForLoopGraphInfo
        from ..device_ir import RootGraphInfo
        from ..device_ir import control_flow_parent_entries
        from ..device_ir import device_loop_bounds
        from ..inductor_lowering import ReductionLowering

        spec = env.config_spec
        fact = spec.reduction_kernel_fact
        if (
            not env.settings.static_shapes
            or env.settings.fast_math
            or fact is None
            or len(fact.reductions) != 1
            or spec.matmul_facts
            or spec.reduction_loops
            or len(device_ir.grid_block_ids) != 1
            or len(device_ir.root_ids) != 1
            or len(device_ir.graphs) != 2
        ):
            return None
        (grid,) = device_ir.grid_block_ids
        if len(grid) != 2:
            return None
        outer, inner = grid
        (red,) = fact.reductions
        r = red.block_id
        axis_ids = {outer, inner, r}
        if (
            red.category != ReductionCategory.USER_TILE
            or inner not in fact.coalescing_sensitive_block_ids
            or fact.non_reduction_loop_block_ids
            or set(fact.grid_axis_block_ids) != {outer, inner}
            or len(axis_ids) != 3
            or set(spec.block_sizes.valid_block_ids()) != axis_ids
            or set(spec.num_threads.valid_block_ids()) != axis_ids
            or {block.block_id for block in env.block_sizes} != axis_ids
        ):
            return None

        graphs = {g.graph_id: g for g in device_ir.graphs}
        root, loop = graphs.get(device_ir.root_ids[0]), graphs.get(red.graph_id)
        if (
            not isinstance(root, RootGraphInfo)
            or not isinstance(loop, ForLoopGraphInfo)
            or loop.block_ids != [r]
        ):
            return None
        parents = {
            child: entry[0]
            for child, entry in control_flow_parent_entries(device_ir.graphs).items()
        }
        owner = parents.get(loop.graph_id)
        if (
            owner is None
            or owner.graph is not root.graph
            or owner.target is not _for_loop
        ):
            return None
        reductions = [
            lowering
            for node in loop.graph.nodes
            if isinstance(lowering := node.meta.get("lowering"), ReductionLowering)
        ]
        if (
            len(reductions) != 1
            or reductions[0].block_index != r
            or reductions[0].reduction_type != "sum"
            or reductions[0].buffer.get_dtype() != torch.float32
        ):
            return None
        tail = [node for node in root.graph.nodes if node.op != "output"][-1]
        stores = [memory for memory in spec.memory_op_facts if memory.kind == "store"]
        if tail.target is not store or len(stores) != 1:
            return None
        (out,) = stores
        sizes = [env.block_sizes[bid].size for bid in (outer, inner, r)]
        if not all(isinstance(size, int) for size in sizes):
            return None
        rows, columns, span = (cast("int", size) for size in sizes)
        if (
            out.graph_id != root.graph_id
            or out.dtype != torch.float32
            or out.subscript_block_ids != (outer, inner)
            or out.subscript_affine_block_ids != (outer, inner)
            or out.subscript_index_scales != (1, 1)
            or out.subscript_strides != (columns, 1)
            or out.subscript_extents != (rows, columns)
            or out.accessed_numel != rows * columns
        ):
            return None
        has_carry = False
        for step in fact.live_tile_steps:
            carries = [tile for tile in step if tile.kind == "carry"]
            if not carries:
                continue
            if len(carries) != 1:
                return None
            (tile,) = carries
            if tile.itemsize != 4 or tile.dim_block_ids != (outer, inner):
                return None
            has_carry = True
        if not has_carry or device_loop_bounds(loop, parents, r) != (0, span):
            return None

        reference = spec.autotune_reference_config()
        blocks = {item.block_id: item for item in spec.block_sizes}
        sizes_by_id = dict(
            zip(
                (item.block_id for item in spec.block_sizes),
                cast("list[int]", reference.config["block_sizes"]),
                strict=True,
            )
        )
        tile_y, tile_x, tile_r = (sizes_by_id[bid] for bid in (outer, inner, r))
        # One SIMD-width of repeated reference tiles amortizes the new
        # group collective; do not coarsen small grids or huge lane loops.
        if (
            span < SIMD_WIDTH * tile_r
            or not 1 < tile_y <= MAX_LANE_COPIES
            or tile_x < 2
        ):
            return None
        groups = (-(-rows // tile_y)) * (-(-columns // tile_x))
        if groups < SIMD_WIDTH:
            return None
        budget = threadgroup_budget(reference, device_ir=device_ir)
        # Keep or shrink the reference reduction tile to fit beside the
        # contiguous output axis; never grow its live working set.
        limit = min(tile_r, budget // tile_x)
        if limit < 2:
            return None
        width = 1 << (limit.bit_length() - 1)
        fragment = blocks[r]._fragment(spec)
        if not fragment.low <= width <= fragment.high:
            return None
        sizes_by_id[r] = width
        return Config.from_dict(
            reference.config
            | {
                "block_sizes": [
                    sizes_by_id[item.block_id] for item in spec.block_sizes
                ],
                "num_threads": [
                    1 if item.block_id == outer else 0 for item in spec.num_threads
                ],
            }
        )
