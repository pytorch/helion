"""Vectorize a dense pointwise tile when its short rows cut across packets.

The whole tile is contiguous even if one row does not fill the last
packet. Fetch the dense values as aligned groups of four, but compute
the row coordinate of every scalar separately for the broadcast input.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import NamedTuple

import torch

from ...language import memory_ops
from ..compile_environment import CompileEnvironment
from ..device_ir import control_flow_child_graph_ids
from ..reduction_strategy import PersistentReductionStrategy
from ..tile_strategy import PerThreadFlattenedTileStrategy
from .coalesced_transpose_copy import _static_extent
from .coalesced_transpose_copy import _symnode_bid
from .emitters.memory_access import _cute_scalar_pointer_expr
from .lane_memory_order import unversioned_aot_holds_the_code
from .memory_ops import cute_tensor_base_is_aligned
from .packet_access import render_packet_load
from .promote_output_axis import _access_tensor
from .transposed_stores import root_tile_begin

if TYPE_CHECKING:
    from ..device_ir import DeviceIR
    from ..generate_ast import GenerateAST
    from ..tile_strategy import DeviceGridState


def direct_row_io(
    env: CompileEnvironment, ir: DeviceIR
) -> tuple[list[torch.Tensor], list[torch.Tensor]] | None:
    """Keep the new packet layouts on direct inputs and fresh outputs.

    Unversioned AOT dispatch doesn't distinguish pointer residues. An
    absolute-offset view built in the wrapper can also differ in alignment
    from its stand-in during tracing. Keep both on the original paths.
    """
    if (
        unversioned_aot_holds_the_code(env)
        or not env.config_spec.pointwise_facts
        or len(ir.root_ids) != 1
    ):
        return None
    inputs: list[torch.Tensor] = []
    outputs: list[torch.Tensor] = []
    for node in ir.graphs[ir.root_ids[0]].graph.nodes:
        # Branches and nested loops have their own accesses. This proof is
        # only for a straight-line root, even if codegen inlines a branch.
        if control_flow_child_graph_ids(node):
            return None
        if node.target not in (memory_ops.load, memory_ops.store):
            continue
        t = _access_tensor(node)
        if t is None:
            return None
        if node.target is memory_ops.load:
            if env.tensor_input_source(t) is None:
                return None
            inputs.append(t)
        else:
            if not env.tensor_storage_is_compiler_allocated(t):
                return None
            outputs.append(t)
    return (inputs, outputs) if inputs and outputs else None


class _Tile(NamedTuple):
    block: int
    axis: int
    count: int
    columns: int
    threads: int
    trips: int
    mask: str


def _tile(cg: GenerateAST, grid: DeviceGridState) -> _Tile | None:
    """The CTA covers complete contiguous rows and divides them into whole vectors."""
    env = CompileEnvironment.current()
    spec = env.config_spec
    fn = cg.device_function
    if (
        not env.settings.static_shapes
        or not spec.pointwise_facts
        or len(grid.block_ids) != 1
        or len(spec.grid_block_ids) != 1
        or grid.block_ids[0] != spec.grid_block_ids[0]
        or len(spec.reduction_block_ids) != 1
        or len(cg.host_function.device_ir.root_ids) != 1
        or not isinstance(grid.strategy, PerThreadFlattenedTileStrategy)
        or grid.outer_prefix
        or grid.outer_suffix
        or grid.body_finalizers
        or grid.vec_lane_wrappers
        or grid.deferred_vector_ops
        or set(grid.thread_axis_sizes) != {0}
    ):
        return None

    (tile,) = grid.block_ids
    (col,) = spec.reduction_block_ids
    cols = spec.cute_static_reduction_extents.get(col)
    config = fn.config
    widths = config.get("cute_vector_widths")
    policies = config.get("load_eviction_policies", [])
    if (
        not cols
        or cols % 4 == 0
        or not isinstance(widths, list)
        or col not in spec.cute_vector_widths.valid_block_ids()
        or tile not in spec.block_sizes.valid_block_ids()
        or spec.cute_vector_widths.config_get(widths, col, 1) != 4
        or not isinstance(policies, list)
        or any(policies)
    ):
        return None
    axis = fn.tile_strategy.block_id_to_strategy.get((col,))
    if not isinstance(axis, PersistentReductionStrategy) or axis._thread_count != 1:
        return None
    mask = axis.mask_var(col)
    rows = _static_extent(env, tile)
    block = spec.block_sizes.config_get(config.block_sizes, tile, 1)
    if (
        mask is None
        or rows is None
        or rows * cols >= 2**31
        or type(block) is not int
        or block <= 0
        or rows % block
        or root_tile_begin(cg.host_function.device_ir, tile) != 0
        or grid.strategy.mask_var(tile) is not None
        or direct_row_io(env, cg.host_function.device_ir) is None
    ):
        return None
    threads = grid.thread_axis_sizes[0]
    trips, tail = divmod(block * cols, threads * 4)
    if tail or not 1 <= trips <= 8:
        return None
    return _Tile(tile, col, rows, cols, threads, trips, mask)


def _direct(
    node: torch.fx.Node,
    tile: int,
    sizes: tuple[int, ...],
) -> torch.Tensor | None:
    """Only a direct row subscript, with no user mask or extra indexing."""
    env = CompileEnvironment.current()
    x = _access_tensor(node)
    if x is None or not env.traced_strides_hold(x):
        return None
    idx = node.args[1]
    if (
        not isinstance(idx, (tuple, list))
        or len(idx) != len(sizes)
        or not isinstance(idx[0], torch.fx.Node)
        or _symnode_bid(env, idx[0]) != tile
        or (
            len(sizes) == 2 and (not isinstance(idx[1], slice) or idx[1] != slice(None))
        )
        or any(type(axis) is not int for axis in (*x.shape, *x.stride()))
        or tuple(x.shape) != sizes
        or not x.is_contiguous()
    ):
        return None
    return x


def _pointer(buf: str, *axes: str) -> str:
    return ast.unparse(
        ast.parse(_cute_scalar_pointer_expr(buf, list(axes)), mode="eval")
    )


class _Expression(NamedTuple):
    vector: str
    dense: str
    statements: list[ast.Assign]
    value: ast.expr


def _match_body(
    body: list[ast.AST], mask: str, dst: str, side: str, src: str
) -> _Expression | None:
    """Replay only scalar math on two loaded values and constants.

    Matching the ordinary lowering also rejects any additional predicate,
    tile-dependent side effect or use of the old lane coordinates.
    """
    last = body[-1]
    if not (
        isinstance(last, ast.If)
        and isinstance(last.test, ast.Name)
        and last.test.id == mask
        and len(last.body) == 1
        and not last.orelse
        and isinstance(last.body[0], ast.Expr)
        and isinstance(call := last.body[0].value, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "store"
        and not call.keywords
        and len(call.args) == 1
        and ast.unparse(call.func.value) == dst
    ):
        return None
    values: dict[str, str] = {}
    compute: list[ast.Assign] = []
    dense = f"({src}).load() if {mask} else cutlass.Float32(0)"
    for stmt in body[:-1]:
        if (
            not isinstance(stmt, ast.Assign)
            or len(stmt.targets) != 1
            or not isinstance(stmt.targets[0], ast.Name)
        ):
            return None
        operand = ast.unparse(stmt.value)
        if operand in (side, dense):
            if operand in values:
                return None
            values[operand] = stmt.targets[0].id
        else:
            compute.append(stmt)
    if len(values) != 2:
        return None
    allowed = {*values.values(), "cutlass"}
    for expr in [*compute, call.args[0]]:
        for node in ast.walk(expr):
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and node.id not in allowed
            ):
                return None
            if isinstance(node, ast.Call) and ast.unparse(node.func) not in (
                "cutlass.Float32",
                "cutlass.Uint8",
                "cutlass.Int32",
            ):
                return None
        if isinstance(expr, ast.Assign):
            allowed.add(ast.unparse(expr.targets[0]))
    return _Expression(values[side], values[dense], compute, call.args[0])


def lower_pointwise_row_packets(
    cg: GenerateAST, grid: DeviceGridState, body: list[ast.AST]
) -> bool:
    """Lower an FP32 matrix and one broadcast scalar per row to flat packets."""
    root = cg.current_root_graph_info
    if not body or root is None or (plan := _tile(cg, grid)) is None:
        return False
    tile, col, rows, cols, threads, trips, mask = plan
    env = CompileEnvironment.current()
    fn = cg.device_function
    loads = [n for n in root.graph.nodes if n.target is memory_ops.load]
    stores = [n for n in root.graph.nodes if n.target is memory_ops.store]
    if len(loads) != 2 or len(stores) != 1:
        return False
    matrix = [n for n in loads if _direct(n, tile, (rows, cols)) is not None]
    vector = [n for n in loads if _direct(n, tile, (rows,)) is not None]
    if not (len(vector) == len(matrix) == 1):
        return False
    side = _access_tensor(vector[0])
    x = _access_tensor(matrix[0])
    out = _direct(stores[0], tile, (rows, cols))
    if (
        x is None
        or out is None
        or side is None
        or x.dtype != torch.float32
        or out.dtype != torch.float32
        or side.dtype not in (torch.bool, torch.float32)
        or not cute_tensor_base_is_aligned(env, x, 16)
        or not cute_tensor_base_is_aligned(env, out, 16)
        or any(n.kwargs or any(a is not None for a in n.args[2:]) for n in loads)
        or stores[0].kwargs
        or any(a is not None for a in stores[0].args[3:])
    ):
        return False
    side_arg = fn.tensor_arg(side).name
    src = fn.tensor_arg(x).name
    dst = fn.tensor_arg(out).name
    row = grid.strategy.index_var(tile)
    column = fn.tile_strategy.get_reduction_strategy(col).index_var(col)
    side_expr = f"({_pointer(side_arg, row)}).load()"
    if side.dtype == torch.bool:
        side_expr += " != cutlass.Uint8(0)"
    expression = _match_body(
        body, mask, _pointer(dst, row, column), side_expr, _pointer(src, row, column)
    )
    if expression is None:
        return False

    # A vector may straddle two rows. Load all dense words and gather
    # the appropriate side value for each lane before producing any stores.
    origin = grid.strategy.grid_origin_var(tile)
    base = fn.new_var("packet_base")
    step = fn.new_var("packet_step")
    lane = fn.new_var("packet_lane")
    words = fn.new_var("packets")
    aux = fn.new_var("row_values")
    values = fn.new_var("out_words")
    calc = f"{base} = {origin} * {cols} + (cutlass.Int32({step}) * {threads} + cutlass.Int32(cute.arch.thread_idx()[0])) * 4"
    load = render_packet_load(f"{src}.iterator + {base}", 4, "cutlass.Uint32")
    lines = [
        f"{words} = []",
        f"{aux} = []",
        f"for {step} in cutlass.range_constexpr({trips}):",
        f"    {calc}",
        f"    {words}.append({load})",
        f"    for {lane} in cutlass.range_constexpr(4):",
        f"        {row} = cutlass.Int32(cutlass.Uint32({base}+cutlass.Int32({lane})) // cutlass.Uint32({cols}))",
        f"        {aux}.append({side_expr})",
        f"for {step} in cutlass.range_constexpr({trips}):",
        f"    {calc}",
        f"    {values} = []",
        f"    for {lane} in cutlass.range_constexpr(4):",
        f"        {expression.vector} = {aux}[{step}*4+{lane}]",
        f"        {expression.dense} = cutlass.Uint32({words}[{step}][{lane}]).bitcast(cutlass.Float32)",
        *(f"        {ast.unparse(x)}" for x in expression.statements),
        f"        {values}.append(({ast.unparse(expression.value)}).bitcast(cutlass.Uint32))",
        f"    _cute_store_u32_vec({dst}.iterator + {base}, {values})",
    ]
    body[:] = ast.parse("\n".join(lines)).body
    return True
