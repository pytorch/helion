"""Lower a proved normalized partial store directly from one page's PV fragment."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import torch
from torch._inductor.virtualized import V

from ... import exc
from ..ast_extension import statement_from_string
from .analysis.gathered_bf16_mma import unmasked_host_load
from .analysis.gathered_page_finalization import prove_gathered_page_finalization
from .fragment_context import Fragment
from .gathered_softmax import can_pipeline_page
from .gathered_softmax import gathered_softmax_page

if TYPE_CHECKING:
    import ast

    from torch.fx import Node

    from .computed_fragment import FragmentCompiler


def emit_direct_gathered_page(
    compiler: FragmentCompiler, graph: torch.fx.Graph, values: dict[Node, object]
) -> bool:
    """The enclosing conditional needs only its stores; its returned traces are dead."""
    match = prove_gathered_page_finalization(graph, compiler.graphs, compiler.env)
    if match is None:
        return False
    page = match.page
    axis = match.body.block_ids[0]
    output = compiler.host_tensor(match.output)
    width = compiler.df.resolved_block_size(page.value_bid)
    if (
        type(width) is not int
        or match.split_axis not in compiler.offsets
        or page.value_bid not in compiler.offsets
        or axis in compiler.offsets
        or compiler.df.resolved_block_size(match.split_axis) != 1
        or compiler.df.resolved_block_size(axis) != 1
        or any(
            compiler.tile_intervals.get(compiler.offsets[bid]) != (0, extent)
            for bid, extent in (
                (match.split_axis, output.value.size(0)),
                (page.value_bid, output.value.size(2)),
            )
        )
        or not can_pipeline_page(
            compiler.env,
            page,
            width,
            compiler.threads,
        )
    ):
        return False
    table_load = unmasked_host_load(page.qk.page)
    assert table_load is not None
    table = compiler.host_tensor(table_load[0])
    row = table_load[1][0]
    assert type(row) is int
    if table.value.dtype not in (torch.int32, torch.int64) or table.value.ndim != 2:
        return False
    inner = list(match.body.graph.find_nodes(op="placeholder"))
    parent_args = cast("list[Node]", match.loop.args[3])
    inputs = dict(zip(inner, parent_args, strict=True))
    local = values.copy()
    held = list(local.values())
    compiler.held.append(held)

    def evaluate(node: Node) -> object:
        if node not in local:
            for src in node.all_input_nodes:
                evaluate(src)
            with node.meta["location"], V.set_current_node(node):
                local[node] = compiler.node(node, local)
            held.append(local[node])
        return local[node]

    def branch(condition: str) -> ast.If:
        stmt = cast("ast.If", statement_from_string(f"if {condition}:\n    pass"))
        stmt.body.clear()
        compiler.cg.add_statement(stmt)
        return stmt

    new_var = compiler.df.new_var
    try:
        begin = new_var("gathered_page_begin")
        end = new_var("gathered_page_end")
        for name, bound in ((begin, match.loop.args[1]), (end, match.loop.args[2])):
            src = cast("list[Node]", bound)[0]
            compiler.emit(f"{name} = cutlass.Int64({compiler.scalar(evaluate(src))})")
        # The original table load and gathered K/V loads have independent masks
        # and signed-index wrapping. Use the ordinary loop for an invalid lookup.
        raw = compiler.allocate(Fragment((), table.value.dtype, lambda _: "0"))
        held.append(raw)
        ok = new_var("gathered_page_direct")
        compiler.emit(f"{ok} = cutlass.Boolean(False)")
        eligible = branch(
            f"({begin} >= 0) & ({begin} < {compiler.sym(table.value.size(1))})"
            f" & ({row} < {compiler.sym(table.value.size(0))}) & ({end} > {begin})"
            f" & ({end} - {begin} == 1)"
        )
        with compiler.cg.set_statements(cast("list[ast.AST]", eligible.body)):
            leader = branch(f"{compiler.thread} == 0")
            with compiler.cg.set_statements(cast("list[ast.AST]", leader.body)):
                at = f"cutlass.Int64({row}) * cutlass.Int64({compiler.host_stride(table, 0)}) + {begin} * cutlass.Int64({compiler.host_stride(table, 1)})"
                compiler.emit(
                    f"{raw.storage}[0] = ({table.name}.iterator + ({at})).load()"
                )
            compiler.emit("cute.arch.sync_threads()")
            physical = new_var("gathered_physical_page")
            compiler.emit(f"{physical} = cutlass.Int64({raw.storage}[0])")
            limits = list(
                dict.fromkeys(
                    compiler.sym(compiler.host_tensor(n).value.size(0))
                    for n in (page.qk.rhs, page.value)
                )
            )
            compiler.emit(
                f"{ok} = "
                + " & ".join(
                    f"(({physical} >= -cutlass.Int64({n})) & ({physical} < cutlass.Int64({n})))"
                    for n in limits
                )
            )
        compiler.emit("cute.arch.sync_threads()")
        direct = branch(ok)
        with compiler.cg.set_statements(cast("list[ast.AST]", direct.body)):
            page_values = {
                page.qk.page: raw,
                page.limit: evaluate(inputs[page.limit]),
                page.previous_numerator: evaluate(inputs[page.previous_numerator]),
            }
            held.extend(page_values.values())
            compiler.offsets[axis], compiler.bounds[axis] = begin, end
            try:
                result = gathered_softmax_page(
                    compiler,
                    match.body.graph,
                    page_values,
                    direct_output=(match.output, match.split_axis),
                )
            finally:
                del compiler.offsets[axis]
                del compiler.bounds[axis]
            if result is None:
                raise exc.InvalidConfig(
                    "the staged gathered page cannot finalize this partial"
                )
            local[match.maximum], local[match.denominator] = result
            held.extend(result)
            if match.tail is not None:
                evaluate(match.tail)
            compiler.flush_pending_barrier()
    finally:
        compiler.held.pop()
    with compiler.cg.set_statements(cast("list[ast.AST]", direct.orelse)):
        compiler.graph(
            graph, values.copy(), output_indices=frozenset(), allow_direct_store=False
        )
        compiler.flush_pending_barrier()
    compiler.used_gathered_direct_store = True
    return True
