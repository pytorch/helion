"""Lower consecutive Pallas root loops to ordered invocations."""

from __future__ import annotations

import ast
import copy
import dataclasses
from typing import TYPE_CHECKING

import torch

from ..ast_extension import ExtendedAST
from ..ast_extension import statement_from_string
from ..device_ir import GraphInfo
from ..device_ir import HelperFunctionGraphInfo
from ..device_ir import KernelPhase
from ..device_ir import codegen_node_order
from ..emitter_protocols import KernelGenerator
from ..generate_ast import GenerateAST
from ..generate_ast import _generate_ast
from ..generate_ast import emit_main_def
from ..output_header import get_needed_import_lines

if TYPE_CHECKING:
    from ...runtime.config import Config
    from ..emitter_protocols import KernelTransforms
    from ..host_function import HostFunction


def _empty_graph(graph_id: int) -> GraphInfo:
    graph = torch.fx.Graph()
    graph.output(None)
    return GraphInfo(graph_id, graph)


def _root_module(
    host: HostFunction,
    index: int,
    graphs: list[GraphInfo],
    config: Config,
    transforms: KernelTransforms,
) -> ast.Module:
    # Keep graph and block IDs (and hence config slots) stable. Tiling
    # and transfer planning walk the entire graph list, so hide accesses
    # from the other launches, even when they touch the same tensor.
    ir = copy.copy(host.device_ir)
    root_id = ir.root_ids[index]
    active = {i for i, _ in codegen_node_order(graphs, [root_id], unreached=False)}
    # Scan and reduction combiners are pure helper graphs referenced by
    # ID, outside the control-flow edges followed by codegen_node_order.
    ir.graphs = [
        info
        if i in active or isinstance(info, HelperFunctionGraphInfo)
        else _empty_graph(i)
        for i, info in enumerate(graphs)
    ]
    original = ir.root_nodes[index]
    assert isinstance(original, ExtendedAST)
    root = original.copy()
    root._root_id = 0
    assert isinstance(root, ast.For)
    ir.root_ids = [root_id]
    ir.root_nodes = [root]
    ir.grid_block_ids = [ir.grid_block_ids[index]]
    ir.task_families = [ir.task_families[index]]
    ir.phases = [KernelPhase([0], [root])]
    ir.implicit_dependency_starts = frozenset()
    ir.tile_dependency_graph = None
    # Allocations and the return live in the enclosing host. Every local
    # output here is a real buffer, since another launch may read or
    # partially overwrite it.
    stage = copy.copy(host)
    stage.definition = dataclasses.replace(
        host.definition, name=f"{host.name}_root_{index}", body=[root]
    )
    stage.partial_program = True
    stage.device_ir = ir
    ir.host_function = stage
    return _generate_ast(
        stage,
        config,
        False,
        _codegen_graphs=ir.graphs,
        _memory_counters=transforms.memory_counters,
        store_transform=transforms.store_transform,
        load_transform=transforms.load_transform,
        extra_params=transforms.extra_params,
    )


def _generate(
    host: HostFunction,
    config: Config,
    emit_repro_caller: bool,
    transforms: KernelTransforms,
) -> ast.Module:
    # Each invocation gets its own PID origin, BlockSpecs, scratch and
    # launch cache. Generate the original host code once so all launches
    # share the same allocations and views.
    outer = GenerateAST(
        host,
        config,
        codegen_graphs=transforms.codegen_graphs,
        extra_params=transforms.extra_params,
    )
    definitions: list[ast.stmt] = []
    with outer.device_function:
        for stmt in host.body:
            if not (
                isinstance(stmt, ast.For)
                and isinstance(stmt, ExtendedAST)
                and stmt._root_id is not None
            ):
                outer.add_statement(outer.visit(stmt))
                continue
            if stmt._root_id == 0 and transforms.host_prefix is not None:
                transforms.host_prefix.extend(outer.host_statements)
            module = _root_module(
                host, stmt._root_id, outer.codegen_graphs, config, transforms
            )
            for item in module.body:
                if (
                    isinstance(item, ast.FunctionDef)
                    and item.name == f"{host.name}_root_{stmt._root_id}"
                ):
                    outer.host_statements.extend(item.body)
                elif not isinstance(item, (ast.Import, ast.ImportFrom)):
                    definitions.append(item)
        outer.host_dead_code_elimination()
        wrapper = host.codegen_function_def(
            outer.host_statements, extra_params=transforms.extra_params
        )
    result = ast.Module(
        [*host.codegen_imports(), *outer.module_statements, *definitions, wrapper], []
    )
    if emit_repro_caller:
        result.body.extend((host.codegen_call_function(), emit_main_def()))
    result.body[:0] = [
        statement_from_string(line) for line in get_needed_import_lines(result)
    ]
    return result


ORDERED_ROOTS = KernelGenerator(
    name="pallas_ordered_roots",
    applies=lambda host, config, transforms: len(host.device_ir.root_ids) > 1,
    generate=_generate,
)
