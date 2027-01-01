"""CuTe-backend codegen for ops defined in ``helion.language._tracing_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "cute")``
registrations; ``_tracing_ops`` imports it at the bottom so registration keeps
the same eager timing as before.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch._inductor.codegen.simd import constant_repr

from ... import exc
from ...language import _decorators
from ...language import loops
from ...language._tracing_ops import _for_loop
from ...language._tracing_ops import _for_loop_step
from ...language._tracing_ops import _get_symnode
from ...language._tracing_ops import _if
from ...language._tracing_ops import _mask_select
from ...language._tracing_ops import _mask_to
from ...language._tracing_ops import _new_var
from ...language._tracing_ops import _while_loop
from ..ast_extension import ExtendedAST
from ..ast_extension import LoopType
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..ast_read_writes import HELION_BLOCK_UNIFORM_ATTR
from ..compile_environment import CompileEnvironment
from ..dtype_utils import cast_ast
from ..host_function import HostFunction
from ..type_info import GridIndexType
from ..type_info import IterType
from ..type_info import SequenceType
from ..type_info import TileIndexType
from ._ast_pass_utils import HELION_BARRIER_CONTROL_ATTR
from .block_uniform import block_uniform
from .dtypes import masked_select_dtype
from .emitters.memory_access import cute_mask_beside_dims
from .handler_ops import extremum_result_kind
from .state import cute_env_state
from .synthetic_axes import branch_scope

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Sequence

    from ..inductor_lowering import CodegenState


@_decorators.codegen(_get_symnode, "cute")
def _(state: CodegenState) -> ast.AST:
    bypassed = state.device_function.cute_state.tcgen05.hier_k_bypassed_block_ids
    if bypassed and state.fx_node is not None:
        env = CompileEnvironment.current()
        bid = env.resolve_block_id(state.fx_node.meta.get("val"))
        if bid is not None and env.canonical_block_id(bid) in bypassed:
            return expr_from_string("cutlass.Int32(0)")
    return _get_symnode._codegen["common"](state)  # pyrefly: ignore[missing-attribute]


@_decorators.codegen(_for_loop, "cute")
def _cute_for_loop_codegen(state: CodegenState) -> list[object]:
    if (
        state.fx_node is not None
        and state.fx_node
        in state.device_function.cute_state.tcgen05.k_parts_absorbed_loops
    ):
        # Earlier K-part loop absorbed into the chain's final K-part tcgen05
        # pipeline: emit no loop and forward the carried accumulator unchanged.
        args = state.ast_args[3]
        assert isinstance(args, list)
        return list(args)
    if (
        state.fx_node is not None
        and state.fx_node
        in state.device_function.cute_state.tcgen05.side_k_reduction_absorbed_loops
    ):
        # Preceding side K-reduction loop absorbed into the tcgen05 pipeline:
        # emit no loop and forward carried values unchanged.
        args = state.ast_args[3]
        assert isinstance(args, list)
        return list(args)
    if (
        state.fx_node is not None
        and (
            bypass
            := state.device_function.cute_state.tcgen05.hier_k_bypassed_outer_loops.get(
                state.fx_node
            )
        )
        is not None
    ):
        inner_graph_id, k_total = bypass
        inner_state = state._replace(
            proxy_args=[inner_graph_id, [0], [k_total], state.proxy_args[3]],
            ast_args=[
                state.ast_args[0],
                [ast.Constant(0)],
                [ast.Constant(k_total)],
                state.ast_args[3],
            ],
        )
        return state.get_graph(inner_graph_id).codegen(inner_state)
    return _device_loop(state)


@_decorators.codegen(_for_loop_step, "cute")
def _cute_for_loop_step_codegen(state: CodegenState) -> list[object]:
    return _device_loop(state)


def _without_iterations(state: CodegenState) -> CodegenState:
    """``state`` with an empty range for the threads that have to stay out of the ``for`` loop (``elements_beside_dims``)::

    bound = cutlass.Int64(rounds) if mask_1 else cutlass.Int64(0)
    """
    mask = cute_mask_beside_dims(state)
    if mask is None:
        return state
    backend = CompileEnvironment.current().backend

    def text(bound: object) -> str:
        if isinstance(bound, ast.AST):
            return state.codegen.lift(bound).id
        return state.device_function.literal_expr(bound)

    begins, bounds, values = *state.ast_args[1:3], state.proxy_arg(2)
    assert isinstance(begins, list) and isinstance(bounds, list)
    assert isinstance(values, (list, tuple))
    ends = []
    for begin, end, value in zip(begins, bounds, values, strict=True):
        is_float = isinstance(value, torch.Tensor) and value.is_floating_point()
        # (Exact for every bound that a loop can have.)
        dtype = torch.float64 if is_float else torch.int64
        first, last = (
            backend.cast_ast(expr_from_string(text(bound)), dtype)
            for bound in (begin, end)
        )
        bound = expr_from_string(
            f"({{last}} if {mask} else {{first}})", last=last, first=first
        )
        ends.append(state.codegen.lift(bound, prefix="bound"))
    args = [*state.ast_args]
    args[2] = ends
    return state._replace(ast_args=args)


def _mark_barrier_control(state: CodegenState, kind: type[ast.stmt]) -> None:
    """Keep the controlling call on the statement through lane placement.

    A synthetic loop around the statement does not inherit the loads
    that control it.
    """
    from .loop_lengths import barrier_control

    call = state.fx_node
    if call is None or id(call) not in barrier_control(state.codegen).reads:
        return
    for _, stmt in state.codegen.statements_owned_by_node(call):
        if isinstance(stmt, kind):
            setattr(stmt, HELION_BARRIER_CONTROL_ATTR, id(call))


def _device_loop(state: CodegenState) -> list[object]:
    """The loop, as divergent control flow if threads run it a different number of times: some skip a barrier inside."""
    from .loop_lengths import divergent_loops

    state = _without_iterations(state)
    graph = state.get_graph(state.proxy_arg(0))
    if state.fx_node in divergent_loops(state.codegen):
        statements = state.codegen.statements_stack[-1]
        before = len(statements)
        with state.codegen.divergent_control_flow():
            results = graph.codegen(state)
        _refuse_barriers(statements[before:])
    else:
        results = graph.codegen(state)
    _mark_barrier_control(state, ast.For)
    return results


@_decorators.codegen(_while_loop, "cute")
def _cute_while_loop_codegen(state: CodegenState) -> object:
    from .loop_lengths import divergent_branches

    statements = state.codegen.statements_stack[-1]
    before = len(statements)
    results = state.get_graph(state.proxy_arg(1)).codegen(state)
    if state.fx_node in divergent_branches(state.codegen):
        _refuse_barriers(statements[before:])
    _mark_barrier_control(state, ast.While)
    return results


def _refuse_barriers(statements: Sequence[ast.AST]) -> None:
    """Refuse a barrier in ``statements``, which some threads skip, that a lowering placed without asking whether they do, such as the one of a sum over two warps."""
    from .lane_loops.markers import _is_lane_reduce_marker_assign
    from .one_trip_packets import synchronizes_cta

    for statement in statements:
        for node in ast.walk(statement):
            if not isinstance(node, ast.stmt):
                continue
            # The lane split makes such a sum of a marker.
            marker = _is_lane_reduce_marker_assign(node)
            if synchronizes_cta(node) or (
                marker is not None and marker.group_span > 32
            ):
                raise exc.BackendUnsupported(
                    "cute",
                    "a block-wide barrier inside a branch or loop that some threads "
                    "may skip",
                )


@_decorators.codegen(_if, "cute")
def _(state: CodegenState) -> list[object]:
    """Emit dynamic if-conditions for the CuTe DSL backend.

    CuTe DSL forbids referencing a variable after a dynamic if/else when the
    variable is first defined inside the branches. Pre-declare any such output
    in the outer scope before emitting the if so both branches reassign it.
    """
    from ..ast_extension import create
    from ..device_ir import ElseGraphInfo
    from ..device_ir import IfGraphInfo
    from ..generate_ast import GenerateAST
    from ..inductor_lowering import codegen_call_with_graph
    from .loop_lengths import divergent_branches

    graph_info = state.get_graph(state.proxy_arg(1))
    assert isinstance(graph_info, IfGraphInfo)
    assert isinstance(state.codegen, GenerateAST)

    test = state.ast_arg(0)
    if_args = state.ast_args[3]
    else_args = state.ast_args[4]
    assert isinstance(if_args, list)
    assert isinstance(else_args, list)
    assert all(isinstance(x, ast.AST) for x in if_args)
    assert all(isinstance(x, ast.AST) for x in else_args)
    assert graph_info.else_branch is not None
    else_graph = state.get_graph(graph_info.else_branch)
    assert isinstance(else_graph, ElseGraphInfo)

    # As in ``IfGraphInfo.codegen``, a condition that depends only on block
    # sizes is a constant for this config.  Emit only the live branch, inline:
    # CuTe DSL stages even ``if False:`` bodies, so the dead branch (whose
    # shapes and tile plans need not fit this config) must not be emitted.
    constexpr_test = state.device_function.evaluate_constexpr_condition(
        state.proxy_arg(0)
    )
    if constexpr_test is not None:
        live_graph, live_args = (
            (graph_info.graph, if_args)
            if constexpr_test
            else (else_graph.graph, else_args)
        )
        live_outputs = codegen_call_with_graph(state.codegen, live_graph, [*live_args])
        # The ``_phi`` nodes merging the two sides see the live names on both.
        live_return_names = graph_info.get_branch_return_names(
            state, live_outputs, 0 if constexpr_test else 1
        )
        return [expr_from_string(n) for n in live_return_names * 2]

    # Tag each branch with the dynamic ``_if`` node identity so synthetic
    # ``hl.arange`` axes allocated in mutually-exclusive branches can share a
    # single thread axis (only one branch runs per program instance).
    assert state.fx_node is not None
    if_node_id = id(state.fx_node)
    # A condition every thread of the CTA evaluates alike sends the whole
    # block down one side, where a block-wide barrier is convergent.
    uniform = block_uniform(state.fx_node.args[0])

    if_body_stmts: list[ast.AST] = []
    with (
        state.codegen.set_statements(if_body_stmts),
        branch_scope(state.codegen, if_node_id, 0, divergent=not uniform),
    ):
        if_outputs = codegen_call_with_graph(
            state.codegen, graph_info.graph, [*if_args]
        )
        if_outputs = graph_info.copy_outer_outputs(state, if_outputs, 0)

    else_body_stmts: list[ast.AST] = []
    with (
        state.codegen.set_statements(else_body_stmts),
        branch_scope(state.codegen, if_node_id, 1, divergent=not uniform),
    ):
        else_outputs = codegen_call_with_graph(
            state.codegen, else_graph.graph, [*else_args]
        )
        else_outputs = graph_info.copy_outer_outputs(state, else_outputs, 1)
    if state.fx_node in divergent_branches(state.codegen):
        _refuse_barriers([*if_body_stmts, *else_body_stmts])

    # CuTe DSL requires a variable assigned in a branch to keep the type it
    # had before the if, but emitted values keep their DSL type (index math
    # on Int64 shape arguments, fp32 math on 16-bit tensors), which can
    # differ from the FX dtype.  A variable first defined inside both
    # branches is pre-declared in the outer scope (so CuTe DSL can also
    # resolve it after the if/else), a tensor with its FX dtype and a float
    # as a Float32, and both branches cast to that type; the phi pass later
    # renames the else-branch's name to match the if-branch's name, so the
    # if-branch name is the canonical one.  A variable one branch leaves
    # unchanged keeps its type, which is only known at trace time, so the
    # other branch casts its new value to the type of the value from before
    # the if; so do both branches for a float that was a float before the
    # if.  Each cast binds a fresh name: later passes read ``x = f(x)`` as a
    # value carried across lanes.
    assert graph_info.branches_outputs is not None
    backend = CompileEnvironment.current().backend
    graph_outputs = [
        cast("tuple[object, ...]", graph.find_nodes(op="output")[0].args[0])
        for graph in (graph_info.graph, else_graph.graph)
    ]
    outputs = ([*if_outputs], [*else_outputs])
    statements = (if_body_stmts, else_body_stmts)
    if_return_names, else_return_names = graph_info.get_branches_return_names(
        state, if_outputs, else_outputs
    )
    outer_floats = graph_info.outer_float_names(state)
    assert graph_info.output_variables is not None
    for entries, variable, if_name, else_name in zip(
        graph_info.branches_outputs,
        graph_info.output_variables,
        if_return_names,
        else_return_names,
        strict=True,
    ):
        indices = {
            branch: entry
            for branch, entry in enumerate(entries)
            if isinstance(entry, int)
        }
        if not indices:
            continue
        branch, index = next(iter(indices.items()))
        fx_out = graph_outputs[branch][index]
        val = fx_out.meta.get("val") if isinstance(fx_out, torch.fx.Node) else None
        # The value the variable has ahead of the if, where the join has to
        # keep its type: what the other branch passes through, or for a
        # float that both branches rebind, the float they take as an
        # argument.
        live_in = None if len(indices) == 2 else (if_name, else_name)[1 - branch]
        if isinstance(val, torch.Tensor):
            dtype = val.dtype
        elif isinstance(val, torch.SymFloat):
            # A float has no FX dtype to round to. Keep its existing DSL
            # type or declare a new float with the launcher's Float32.
            # join_cast refuses any loss of precision. For a mixed tunable
            # sum both definitions were widened, so declare a Float64 even
            # when both arms replace an older Float32 binding.
            wide = val.node.expr in HostFunction.current().compiler_state.double_joins
            dtype = torch.float64 if wide else torch.float32
            if live_in is None and not wide:
                live_in = outer_floats.get(variable)
        else:
            continue
        exact = ", exact=True" if isinstance(val, torch.SymFloat) else ""
        if live_in is None:
            initial = f"{backend.dtype_str(dtype)}(0)"
        else:
            initial = state.device_function.new_var(f"{live_in}_before_if")
            state.add_statement(statement_from_string(f"{initial} = {live_in}"))
        if live_in is None and not exact:
            values = {
                side: backend.cast_ast(cast("ast.AST", outputs[side][entry]), dtype)
                for side, entry in indices.items()
            }
        else:
            values = {
                side: expr_from_string(
                    f"_cute_join_cast({{value}}, {initial}{exact})",
                    value=cast("ast.AST", outputs[side][entry]),
                )
                for side, entry in indices.items()
            }
        for branch, value in values.items():
            joined = state.device_function.new_var((if_name, else_name)[branch])
            with state.codegen.set_statements(statements[branch]):
                state.codegen.add_statement(
                    statement_from_string(f"{joined} = {{value}}", value=value)
                )
            outputs[branch][indices[branch]] = expr_from_string(joined)
        if len(indices) == 2:
            # CuTe DSL resolves the name behind the if only when it is
            # defined ahead of it.
            joined = cast("ast.Name", outputs[0][indices[0]]).id
            state.add_statement(statement_from_string(f"{joined} = {initial}"))
    if_return_names, else_return_names = graph_info.get_branches_return_names(
        state, *outputs
    )

    if not if_body_stmts:
        if_body_stmts.append(ast.Pass())
    if not else_body_stmts:
        else_body_stmts.append(ast.Pass())
    if_ast_node = create(ast.If, test=test, body=if_body_stmts, orelse=else_body_stmts)
    if uniform:
        setattr(if_ast_node, HELION_BLOCK_UNIFORM_ATTR, True)
    state.add_statement(if_ast_node)
    _mark_barrier_control(state, ast.If)

    return cast(
        "list[object]",
        [expr_from_string(n) for n in if_return_names]
        + [expr_from_string(n) for n in else_return_names],
    )


def _tile_mask_expr(
    state: CodegenState,
    tensor: torch.Tensor,
    block_ids: Collection[int] | None = None,
) -> str | None:
    """The mask of the active tiles over ``tensor``'s dims (of the canonical
    ``block_ids`` only, if given), or None when no such dim has a masked
    tile."""
    env = CompileEnvironment.current()
    mask_exprs: list[str] = []
    input_sizes = [*tensor.size()]
    for dim, size in enumerate(input_sizes):
        if (
            (index := env.resolve_block_id(size)) is not None
            and (block_ids is None or env.canonical_block_id(index) in block_ids)
            and (mask_var := state.codegen.mask_var(index)) is not None
        ):
            expand = state.tile_strategy.expand_str(input_sizes, dim)
            expr = f"({mask_var}{expand})"
            if expr not in mask_exprs:
                mask_exprs.append(expr)
    if not mask_exprs:
        return None
    return " and ".join(mask_exprs)


def _masked_select(
    state: CodegenState,
    tensor: torch.Tensor,
    other: Callable[[torch.dtype], ast.AST],
    block_ids: Collection[int] | None = None,
) -> ast.AST:
    """``(tensor if mask else other)`` for the active tiles' mask (of
    ``block_ids`` only, if given), at ``tensor``'s dtype; ``other(dtype)``
    renders the fallback at the dtype the select runs in.  ``tensor`` itself
    where no such tile is masked."""
    mask_expr = _tile_mask_expr(state, tensor, block_ids)
    if mask_expr is None:
        return state.ast_arg(0)
    input_dtype = tensor.dtype
    select_dtype = masked_select_dtype(input_dtype)
    result = expr_from_string(
        "({expr} if {mask} else {other})",
        expr=cast_ast(state.ast_arg(0), select_dtype),
        mask=expr_from_string(mask_expr),
        other=other(select_dtype),
    )
    if select_dtype != input_dtype:
        result = cast_ast(result, input_dtype)
    return result


def _constant_other(value: float | bool) -> Callable[[torch.dtype], ast.AST]:
    """A masked select's constant ``value`` in the select's dtype."""
    return lambda dtype: CompileEnvironment.current().backend.cast_ast(
        expr_from_string(constant_repr(value)), dtype
    )


@_decorators.codegen(_new_var, "cute")
def _(state: CodegenState) -> object:
    """The plain copy of the common codegen (``kept = v``).  The copy of a
    variable that holds an extremum's result holds it too
    (``CuteDeviceFunctionState.extremum_results``): an extremum that reads
    the copy chains with that extremum (``handler_ops._nan_extremum``)."""
    copy = _new_var._codegen["common"](state)  # pyrefly: ignore[missing-attribute]
    value = state.ast_arg(0)
    if isinstance(copy, ast.Name) and isinstance(value, ast.Name):
        device_function = state.device_function
        kind = extremum_result_kind(device_function, value.id)
        if kind is not None:
            device_function.cute_state.extremum_results[copy.id] = kind
    return copy


@_decorators.codegen(_mask_to, "cute")
def _(state: CodegenState) -> ast.AST:
    tensor = state.proxy_arg(0)
    assert isinstance(tensor, torch.Tensor)
    other = state.proxy_arg(1)
    assert isinstance(other, (int, float, bool))
    return _masked_select(state, tensor, _constant_other(other))


@_decorators.codegen(_mask_select, "cute")
def _(state: CodegenState) -> ast.AST:
    tensor = state.proxy_arg(0)
    assert isinstance(tensor, torch.Tensor)
    block_ids = state.proxy_arg(2)
    assert isinstance(block_ids, tuple)
    other = state.proxy_arg(1)
    if isinstance(other, (int, float, bool)):
        return _masked_select(state, tensor, _constant_other(other), block_ids)
    return _masked_select(
        state, tensor, lambda dtype: cast_ast(state.ast_arg(1), dtype), block_ids
    )


@_decorators.codegen(loops.tile, "cute")
def _cute_tile_codegen(state: CodegenState) -> ast.AST:
    """Drop the collapsed unit-grid batch axis and substitute its extent into
    the unit-M axis when ``collapse_unit_m_shared_weight_batch_pass`` turned
    ``hl.tile([B, 1, N], block_size=[1, None, None])`` into a 2-D ``[B, N]``
    root grid."""
    env = CompileEnvironment.current()
    collapses = cute_env_state(env).unit_m_batch_collapse
    if not collapses:
        return loops._codegen_loop_helper(state)

    for_loop = ExtendedAST.current()[-2]
    type_info = ExtendedAST.current()[-1]._type_info
    if (
        not isinstance(for_loop, ast.For)
        or for_loop._loop_type != LoopType.GRID
        or not isinstance(type_info, IterType)
    ):
        return loops._codegen_loop_helper(state)
    indices_raw = (
        type_info.inner.unpack()
        if isinstance(type_info.inner, SequenceType)
        else [type_info.inner]
    )
    if not all(isinstance(t, (TileIndexType, GridIndexType)) for t in indices_raw):
        return loops._codegen_loop_helper(state)
    block_ids = [cast("TileIndexType | GridIndexType", t).block_id for t in indices_raw]
    collapse = collapses.get(tuple(block_ids))
    if collapse is None:
        return loops._codegen_loop_helper(state)
    b_pos, m_pos = collapse
    begin_or_end, end_arg = state.proxy_args[:2]
    if end_arg is None:
        ends = (
            list(begin_or_end)
            if isinstance(begin_or_end, (list, tuple))
            else [begin_or_end]
        )
        begins: list[object] = [0] * len(ends)
    else:
        begins = (
            list(begin_or_end)
            if isinstance(begin_or_end, (list, tuple))
            else [begin_or_end]
        )
        ends = list(end_arg) if isinstance(end_arg, (list, tuple)) else [end_arg]
    ends[m_pos] = ends[b_pos]
    begins[m_pos] = begins[b_pos]
    new_block_ids = [bid for idx, bid in enumerate(block_ids) if idx != b_pos]
    new_begins = [v for idx, v in enumerate(begins) if idx != b_pos]
    new_ends = [v for idx, v in enumerate(ends) if idx != b_pos]
    new_proxy_args = list(state.proxy_args)
    if end_arg is None:
        new_proxy_args[0] = new_ends
    else:
        new_proxy_args[0] = new_begins
        new_proxy_args[1] = new_ends
    if (
        len(new_proxy_args) > 2
        and isinstance(new_proxy_args[2], (list, tuple))
        and len(new_proxy_args[2]) == len(block_ids)
    ):
        new_proxy_args[2] = [
            v for idx, v in enumerate(new_proxy_args[2]) if idx != b_pos
        ]
    state.tile_strategy.codegen_grid(
        state._replace(proxy_args=new_proxy_args), new_block_ids, None
    )
    return expr_from_string("None")
