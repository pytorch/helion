"""Emit a certified split reduction with one weight vector per CTA."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import cast

import torch

from ... import exc
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..inductor_lowering import codegen_call_with_graph
from ..tile_strategy import DeviceGridState
from . import target_facts
from .analysis.match_common import input_closure
from .analysis.split_weighted_merge import prove_split_weighted_merge
from .gathered_launch import gathered_launch_compatible
from .gathered_softmax import aligned_packets
from .gathered_softmax import emit_gathered_softmax_preamble
from .split_merge_layout import merge_scratch_bytes
from .split_merge_layout import supports_tile

if TYPE_CHECKING:
    from ..generate_ast import GenerateAST


def emit_split_weighted_merge(cg: GenerateAST) -> bool:
    ir = cg.host_function.device_ir
    root = cg.current_root_graph_info
    grid = cg.current_grid_state
    df = cg.device_function
    if (
        root is None
        or len(ir.root_ids) != 2
        or root.graph_id != ir.root_ids[-1]
        or len(ir.grid_block_ids[-1]) != 2
        or not isinstance(grid, DeviceGridState)
        or not df.config.get("cute_fragment_half_mma")
        or not gathered_launch_compatible(df.config.config)
    ):
        return False
    env = CompileEnvironment.current()
    row, col = ir.grid_block_ids[-1]
    spec = env.config_spec
    tile_rows = df.resolved_block_size(row)
    tile_cols = df.resolved_block_size(col)
    if type(tile_rows) is not int or type(tile_cols) is not int:
        return False
    parallel = bool(df.config.get("cute_parallel_split_merge"))
    if not parallel and (
        (tile_rows, tile_cols) != (1, 128)
        or any(
            lane != (128 if item.block_id == col else 1)
            for item, lane in zip(spec.num_threads, df.config.num_threads, strict=True)
        )
    ):
        return False
    proof = prove_split_weighted_merge(
        root.graph, cg.codegen_graphs, env, row, col, parallel=parallel
    )
    if proof is None:
        return False
    out_tensor = cast("torch.Tensor", proof.output.meta["val"])
    if parallel:
        rows, columns = out_tensor.shape
        if not supports_tile(
            rows, columns, proof.capacity, tile_rows, tile_cols
        ) or not aligned_packets(
            env, cast("torch.Tensor", proof.values.meta["val"]), 16, dtype=torch.float32
        ):
            raise exc.InvalidConfig(
                "parallel split merge requires complete tiles of aligned FP32 packets"
            )
        capacity = target_facts.per_cta_smem_capacity_bytes(env.device)
        producer_bytes = df.cute_state.lanes.gathered_phase_smem_bytes
        required = (producer_bytes + 15) // 16 * 16 + merge_scratch_bytes(
            tile_rows, tile_cols, proof.capacity
        )
        if not capacity or required > capacity:
            raise exc.InvalidConfig(
                f"parallel split merge and its producer need {required} shared bytes"
            )
    for axis, extent in zip((row, col), out_tensor.shape, strict=True):
        dim = grid.block_id_to_info[axis]
        if dim.begin_expr != 0 or dim.end_expr != extent:
            return False
    # Both helpers implement the unit-split source loop. Parallel split shards
    # reassociate its FP32 additions; the ordinary helper keeps their order.
    split_tile = df.resolved_block_size(proof.split_axis)
    if type(split_tile) is not int or split_tile != 1:
        return False
    # Only the already certified scalar prefix is projected. Let the ordinary
    # lowering interpret its original signed arithmetic, indexing and divisors.
    prefix = torch.fx.Graph()
    copies = {}
    nodes = input_closure(proof.live)
    for n in root.graph.nodes:
        if n in nodes:
            copies[n] = prefix.node_copy(n, copies.__getitem__)
    prefix.output([copies[proof.live]])
    (live,) = codegen_call_with_graph(cg, prefix, [])
    assert isinstance(live, ast.AST)
    names = [
        df.tensor_arg(
            cast("torch.Tensor", n.meta["val"]), prefer_name=cast("str", n.args[0])
        ).name
        for n in (proof.scores, proof.values, proof.output)
    ]
    emit_gathered_softmax_preamble(cg)
    helper = "parallel_split_weighted_merge" if parallel else "split_weighted_merge"
    geometry = f", {tile_rows}, {tile_cols}, {proof.capacity}" if parallel else ""
    math_option = ", fast_math=True" if env.settings.fast_math else ""
    cg.add_statement(
        statement_from_string(
            f"_helion_gathered_softmax.{helper}({', '.join(names)}, "
            f"{grid.strategy.grid_origin_var(row)}, {grid.strategy.grid_origin_var(col)}, {{live}}{geometry}{math_option})",
            live=live,
        )
    )
    return True
