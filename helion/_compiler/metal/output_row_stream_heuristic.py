"""Search a one-element-per-thread layout for wide, output-dominated rows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.fx import Node

from ...autotuner.config_spec import ReductionCategory
from ...language.atomic_ops import ATOMIC_OPS
from ._constants import MAX_THREADS_PER_THREADGROUP
from .loop_counter import steps_fit_int
from .row_reduction_heuristic import MetalRowReductionHeuristic
from .row_reduction_heuristic import _reduces_pass_after_loop
from .row_reduction_heuristic import sibling_row_loop_blocks
from .scalar_partition import full_thread_tile_config

if TYPE_CHECKING:
    from ...autotuner.config_spec import MemoryOpFact
    from ...runtime.config import Config
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR


class MetalOutputRowStreamHeuristic(MetalRowReductionHeuristic):
    """One element per thread when only the final pass streams, by default.

    The packed row seeds give each thread multiple serial elements. For a
    long, contiguous output pass with few auxiliary accesses, one element per
    thread without the full threadgroup's occupancy cost is the default, and
    a seed the search measures first: cross-entropy's backward over 256,008
    bf16 logits a row (4096 rows, its first pass a sum over each row's label
    alone) ran in 15 ms at it against 44 ms at the 16-element tiles of the
    generic default (M4 Max).  Where ``MetalStreamingReductionHeuristic``
    matches too, its later promotion takes the default.  The earlier pass
    must use only row-invariant scalar inputs: this leaves multi-pass input
    streams to the existing streaming and strict scan seeds.
    """

    name = "metal_output_row_stream"
    promote_seed_to_default = True

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        from ..device_ir import ForLoopGraphInfo
        from ..device_ir import memory_op_slots

        spec = env.config_spec
        if not env.settings.static_shapes or spec.matmul_facts or spec.reduction_loops:
            return []
        plan = sibling_row_loop_blocks(env, device_ir, device_ir.graphs)
        if plan is None:
            return []
        outer, passes = plan
        if (
            len(passes) != 2
            or len(device_ir.graphs) != 3
            or len(device_ir.root_ids) != 1
        ):
            return []
        if _reduces_pass_after_loop(device_ir, passes):
            return []
        blocks = {item.block_id: item for item in spec.block_sizes}
        axes = {outer, *passes}
        if (
            set(blocks) != axes
            or set(spec.num_threads.valid_block_ids()) != axes
            or {item.block_id for item in env.block_sizes} != axes
        ):
            return []
        first, final = passes
        rows, extent = blocks[outer].size_hint, blocks[final].size_hint
        # Use the existing wide-stream tile-count threshold at the proposed
        # width. Choose the widest of a half and a quarter threadgroup that
        # still leaves 128 full streaming tiles per row and keeps each pass's
        # ``int`` loop counter within INT_MAX.

        def fits(width: int) -> bool:
            return extent >= 128 * width and steps_fit_int(
                device_ir, dict.fromkeys(passes, width)
            )

        width = MAX_THREADS_PER_THREADGROUP // 2
        if not fits(width):
            width //= 2
        if rows < 256 or not fits(width):
            return []
        tiles = {outer: 1, first: width, final: width}
        seed = full_thread_tile_config(spec, tiles, [(outer, axis) for axis in passes])
        if seed is None:
            return []
        graphs = {
            graph.block_ids[0]: graph.graph_id
            for graph in device_ir.graphs
            if isinstance(graph, ForLoopGraphInfo) and len(graph.block_ids) == 1
        }
        if set(graphs) != {first, final}:
            return []
        fact = spec.reduction_kernel_fact
        if fact is None or len(fact.reductions) != 1:
            return []
        (reduction,) = fact.reductions
        if (
            reduction.category != ReductionCategory.USER_TILE
            or reduction.graph_id != graphs[first]
            or reduction.block_id != first
        ):
            return []
        memory = spec.memory_op_facts
        stores = [op for op in memory if op.kind == "store"]
        if not stores or not all(
            op.graph_id == graphs[final] and _row_stream(op, outer, final, rows, extent)
            for op in stores
        ):
            return []
        slots = memory_op_slots(device_ir.graphs, device_ir.root_ids)
        # Atomics have no memory-op facts, and number their slots apart from
        # the loads and stores: traffic that the checks below cannot see.
        if any(node.target in ATOMIC_OPS for _, node, _ in slots):
            return []
        nodes = {slot: node for _, node, slot in slots}
        bulk_loads = 0
        for op in memory:
            if op.kind == "store":
                continue
            if op.kind != "load" or op.graph_id not in graphs.values():
                return []
            if op.graph_id == graphs[final] and _row_stream(
                op, outer, final, rows, extent
            ):
                bulk_loads += 1
                continue
            if not _row_scalar(env, op, nodes.get(op.indexing_index), outer):
                return []
        if not bulk_loads:
            return []
        return [seed]


def _row_stream(
    op: MemoryOpFact, outer: int, final: int, rows: int, extent: int
) -> bool:
    return (
        op.tensor_name is not None
        and op.ndim == 2
        # Plain tile subscripts: ``subscript_affine_block_ids`` also resolves
        # an index computed from a tile (``col.index % 32``), which re-reads.
        and op.subscript_block_ids == (outer, final)
        and op.subscript_affine_block_ids == (outer, final)
        and op.subscript_extents == (rows, extent)
        and op.subscript_index_scales == (1, 1)
        and len(op.subscript_strides) == 2
        and op.subscript_strides[0] >= extent
        and op.subscript_strides[1] == 1
        and op.gather_numel is None
        and op.row_gather is None
    )


def _row_scalar(
    env: CompileEnvironment, op: MemoryOpFact, node: Node | None, outer: int
) -> bool:
    if node is None or op.tensor_name is None or op.row_gather is not None:
        return False
    # No dynamic mask can change a nominally scalar access across the pass.
    if len(node.args) != 4 or any(arg is not None for arg in node.args[2:]):
        return False
    if op.ndim == 0:
        return not node.args[1]
    if op.ndim != 1:
        return False
    if op.gather_numel is None:
        return op.subscript_affine_block_ids == (outer,)
    if op.gather_numel != 1:
        return False
    subscripts = node.args[1]
    if not isinstance(subscripts, (list, tuple)) or len(subscripts) != 1:
        return False
    index = subscripts[0]
    if not isinstance(index, Node) or not isinstance(
        value := index.meta.get("val"), torch.Tensor
    ):
        return False
    if (
        value.ndim != 1
        or env.known_equal(value.shape[0], env.block_sizes[outer].var) is False
    ):
        return False
    return _only_row_indices(env, index, outer)


def _only_row_indices(env: CompileEnvironment, index: Node, outer: int) -> bool:
    """Reject hidden column dependencies even after a subscript loses its ID."""
    from ...language.tile_ops import tile_index

    allowed = {
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.div.Tensor_mode,
        torch.ops.aten.remainder.Scalar,
    }
    pending = [index]
    seen: set[Node] = set()
    found_row = False
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.target is tile_index:
            value = node.meta.get("val")
            if (
                not isinstance(value, torch.Tensor)
                or value.ndim != 1
                or env.known_equal(value.shape[0], env.block_sizes[outer].var) is False
            ):
                return False
            found_row = True
        elif (
            node.op == "call_function"
            and node.target in allowed
            and node.all_input_nodes
        ):
            pending.extend(node.all_input_nodes)
        else:
            return False
    return found_row
