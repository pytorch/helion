"""Seed multi-SIMD threadgroups for large contiguous Metal pointwise grids."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ...runtime.config import Config
from ..autotuner_heuristics.registry import AutotunerHeuristic
from ._constants import SIMD_WIDTH
from .scalar_partition import full_thread_tile_config

if TYPE_CHECKING:
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR


class MetalPointwiseHeuristic(AutotunerHeuristic):
    """Coarsen a 1-D streaming grid before searching unrelated knobs.

    The conservative single-SIMD tile spends too much time launching
    threadgroups when it streams millions of elements. The wider default
    does not give a thread more than one value. Search also measures a
    short lane loop, which amortizes each launch further without an
    unbounded increase in live registers.
    """

    name = "metal_pointwise"
    backend = "metal"
    promote_seed_to_default = True

    # Leave at least this many groups at the widest seed. Small grids keep
    # their existing tile so a wider group does not reduce available work.
    MIN_GROUPS = 256
    LAYOUTS = ((256, 256), (512, 128), (512, 256))

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(env.config_spec.pointwise_facts)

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
        if not env.settings.static_shapes or len(device_ir.graphs) != 1:
            return []
        if len(spec.pointwise_facts) != 1 or len(spec.block_sizes) != 1:
            return []
        (fact,) = spec.pointwise_facts
        (block,) = spec.block_sizes
        bid = block.block_id
        if len(device_ir.grid_block_ids) != 1 or tuple(device_ir.grid_block_ids[0]) != (
            bid,
        ):
            return []
        if set(spec.num_threads.valid_block_ids()) != {bid}:
            return []
        if (
            fact.contig_block_ids != (bid,)
            or fact.max_op_slab_numel != 1
            or fact.gather_stride != 1
            or any(
                m.row_gather is not None
                or m.gather_numel is not None
                or (
                    (
                        bid in m.subscript_affine_block_ids
                        or m.accessed_numel >= fact.total_numel
                    )
                    and (m.subscript_block_ids, m.subscript_strides) != ((bid,), (1,))
                )
                for m in spec.memory_op_facts
            )
        ):
            return []
        fragment = block._fragment(spec)
        return [
            Config(
                block_sizes=[width],
                num_threads=[threads],
                num_warps=threads // SIMD_WIDTH,
            )
            for width, threads in cls.LAYOUTS
            if fragment.low <= width <= fragment.high
            and fact.total_numel >= width * cls.MIN_GROUPS
        ]


class MetalNDPointwiseHeuristic(MetalPointwiseHeuristic):
    """Try one coalesced, one-element-per-thread layout for a wide ND grid.

    The square default can leave the innermost memory axis on a slower
    physical thread axis and serialize excess tile positions. Prefer a full
    SIMD group on a common unit-stride axis; if that axis is short, group
    neighboring strips on the next-lowest-stride axis. Keep the default and
    let tuning judge the trade-off between more groups and fewer lane loops.
    """

    name = "metal_nd_pointwise"
    promote_seed_to_default = False
    GROUP_THREADS = (256, 128)

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        spec = env.config_spec
        if (
            not env.settings.static_shapes
            or len(device_ir.graphs) != 1
            or len(device_ir.grid_block_ids) != 1
            or len(spec.pointwise_facts) != 1
        ):
            return []
        (grid,) = device_ir.grid_block_ids
        if not 2 <= len(grid) <= 3 or (
            tuple(grid) != tuple(b.block_id for b in spec.block_sizes)
            or tuple(grid) != tuple(spec.num_threads.valid_block_ids())
        ):
            return []
        (fact,) = spec.pointwise_facts
        if fact.gather_stride != 1 or fact.max_op_slab_numel != 1:
            return []
        common_axes = set(fact.contig_block_ids)
        stride_by_axis = dict.fromkeys(grid, 0)
        stores = 0
        for access in spec.memory_op_facts:
            ids = access.subscript_block_ids
            if (
                access.dtype is None
                or access.row_gather is not None
                or access.gather_numel is not None
                or ids != access.subscript_affine_block_ids
                or any(s != 1 for s in access.subscript_index_scales)
                or len(ids) != len(set(ids))
            ):
                return []
            if access.kind == "store":
                if set(ids) != set(grid) or access.accessed_numel != fact.total_numel:
                    return []
                stores += 1
            for axis, stride in zip(ids, access.subscript_strides, strict=True):
                if axis is None or axis not in stride_by_axis or stride < 0:
                    return []
                if access.kind == "store" and stride == 0:
                    return []
                if stride > 1:
                    common_axes.discard(axis)
                stride_by_axis[axis] = max(stride_by_axis[axis], stride)
        if not stores or len(common_axes) != 1:
            return []
        (contiguous,) = common_axes
        x = grid.index(contiguous)
        y = min(
            (i for i in range(len(grid)) if i != x),
            key=lambda i: stride_by_axis[grid[i]],
        )
        sizes = [b.size_hint for b in spec.block_sizes]
        first: Config | None = None
        for threads in cls.GROUP_THREADS:
            if fact.total_numel < threads * cls.MIN_GROUPS:
                continue
            tile = [1] * len(grid)
            # Round a short contiguous strip up to a power of two. Strips
            # narrower than 3/4 of one SIMD group are below the occupancy
            # floor, rather than being scattered across SIMD lanes.
            tile[x] = min(threads, max(SIMD_WIDTH, 1 << (sizes[x] - 1).bit_length()))
            tile[y] = threads // tile[x]
            covered = math.prod(
                -(-size // t) * t for size, t in zip(sizes, tile, strict=True)
            )
            if 4 * fact.total_numel < 3 * covered:
                continue
            # The first threaded loop dimension maps to Metal's physical
            # x. Preserve the original program-ID order when it is alone.
            order = (
                list(range(len(grid)))
                if tile[y] == 1
                else [x, y, *(i for i in range(len(grid)) if i not in (x, y))]
            )
            seed = full_thread_tile_config(
                spec,
                dict(zip(grid, tile, strict=True)),
                [grid],
                loop_orders=[order],
                pid_type="xyz",
            )
            if seed is None:
                continue
            # A tile that covers the grid exactly leaves no lane idle and
            # masks nothing: on an M4 Pro, 128 threads over a 384-wide axis
            # ran 1.9x faster than 256, whose second tile was half masked.
            # Else the widest group.
            if covered == fact.total_numel:
                return [seed]
            if first is None:
                first = seed
        return [] if first is None else [first]
