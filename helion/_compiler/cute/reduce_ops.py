"""CuTe-backend codegen for ops defined in ``helion.language.reduce_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "cute")``
registrations; ``reduce_ops`` imports it at the bottom so registration keeps the
same eager timing as before.
"""

from __future__ import annotations

import ast
import operator
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import torch
from torch._inductor import ir
from torch._inductor.codegen.simd import constant_repr

from ... import exc
from ...language import _decorators
from ...language.reduce_ops import _fake_reduce_tensor
from ...language.reduce_ops import _reduce

if TYPE_CHECKING:
    from ..device_ir import DeviceIR
    from ..device_ir import HelperFunctionGraphInfo
    from ..inductor_lowering import CodegenState
    from ..reduction_strategy import ReductionStrategy


def _infer_builtin_reduction_type_for_cute(
    state: CodegenState, combine_graph_id: int
) -> str | None:
    return _builtin_reduction_type(_get_helper_graph_info(state, combine_graph_id))


def _builtin_reduction_type(helper_graph_info: HelperFunctionGraphInfo) -> str | None:
    output_values = _helper_graph_output_values(helper_graph_info)
    if output_values is None or len(output_values) != 1:
        return None
    output_node = output_values[0]
    placeholders = list(helper_graph_info.graph.find_nodes(op="placeholder"))
    if len(placeholders) != 2:
        return None
    if not _combines_operands(output_node, *placeholders):
        return None
    return _target_to_builtin_reduction(output_node.target)


def _combines_operands(
    node: torch.fx.Node, left: torch.fx.Node, right: torch.fx.Node
) -> bool:
    """Whether ``node`` applies its op to exactly ``left`` and ``right``.

    A combine that transforms an operand (``torch.maximum(a, b * 2)``),
    repeats one, or passes an extra argument (``alpha=``) is not the built-in
    reduction its op names.  The built-in ops are commutative, so either
    operand order matches.
    """
    return (
        node.op == "call_function"
        and not node.kwargs
        and node.args in ((left, right), (right, left))
    )


def _target_to_builtin_reduction(target: object) -> str | None:
    # torch.maximum/minimum propagate NaN, as the built-in max/min do.
    if target == torch.ops.aten.add.Tensor:
        return "sum"
    if target == torch.ops.aten.maximum.default:
        return "max"
    if target == torch.ops.aten.minimum.default:
        return "min"
    if target == torch.ops.aten.mul.Tensor:
        return "prod"
    return None


def _get_helper_graph_info(
    state: CodegenState, combine_graph_id: int
) -> HelperFunctionGraphInfo:
    from ..device_ir import HelperFunctionGraphInfo

    helper_graph_info = state.get_graph(combine_graph_id)
    assert isinstance(helper_graph_info, HelperFunctionGraphInfo)
    return helper_graph_info


def _helper_graph_output_values(
    helper_graph_info: HelperFunctionGraphInfo,
) -> list[torch.fx.Node] | None:
    output_nodes = list(helper_graph_info.graph.find_nodes(op="output"))
    if len(output_nodes) != 1:
        return None
    output_value = output_nodes[0].args[0]
    if isinstance(output_value, torch.fx.Node):
        return [output_value]
    if not isinstance(output_value, (tuple, list)):
        return None
    nodes: list[torch.fx.Node] = []
    for node in output_value:
        if not isinstance(node, torch.fx.Node):
            return None
        nodes.append(node)
    return nodes


def _infer_tuple_builtin_reduction_types_for_cute(
    state: CodegenState, combine_graph_id: int, tuple_arity: int
) -> tuple[str, ...] | None:
    return _tuple_builtin_reduction_types(
        _get_helper_graph_info(state, combine_graph_id), tuple_arity
    )


def _tuple_builtin_reduction_types(
    helper_graph_info: HelperFunctionGraphInfo, tuple_arity: int
) -> tuple[str, ...] | None:
    output_values = _helper_graph_output_values(helper_graph_info)
    if output_values is None or len(output_values) != tuple_arity:
        return None

    placeholders = list(helper_graph_info.graph.find_nodes(op="placeholder"))
    if len(placeholders) != 2 * tuple_arity:
        return None

    reduction_types: list[str] = []
    for i, output_node in enumerate(output_values):
        if not _combines_operands(
            output_node, placeholders[i], placeholders[i + tuple_arity]
        ):
            return None
        reduction_type = _target_to_builtin_reduction(output_node.target)
        if reduction_type is None:
            return None
        reduction_types.append(reduction_type)
    return tuple(reduction_types)


class _ArgReduce(NamedTuple):
    reduction_type: str
    # A tie keeps the right operand: a left fold over the elements
    # (``hl.reduce``'s reference order) then ends on the last tied element
    # instead of the first.
    tie_keeps_right: bool
    # The ``torch.where`` keeps the left operand when its comparison is false,
    # as every comparison with a NaN is.
    nan_keeps_left: bool


def _infer_tuple_argreduce_type_for_cute(
    state: CodegenState, combine_graph_id: int
) -> _ArgReduce | None:
    return _tuple_argreduce_type(_get_helper_graph_info(state, combine_graph_id))


def _tuple_argreduce_type(
    helper_graph_info: HelperFunctionGraphInfo,
) -> _ArgReduce | None:
    """Match ``(value, index)`` combines that keep the extreme value and its
    index, with ``torch.where`` over one ``>``/``<``/``>=``/``<=`` test."""
    output_values = _helper_graph_output_values(helper_graph_info)
    if output_values is None or len(output_values) != 2:
        return None
    value_where_node, index_where_node = output_values
    if (
        value_where_node.op != "call_function"
        or value_where_node.target != torch.ops.aten.where.self
    ):
        return None
    if (
        index_where_node.op != "call_function"
        or index_where_node.target != torch.ops.aten.where.self
    ):
        return None
    if len(value_where_node.args) != 3 or len(index_where_node.args) != 3:
        return None

    compare_node = value_where_node.args[0]
    if compare_node is not index_where_node.args[0]:
        return None
    if (
        not isinstance(compare_node, torch.fx.Node)
        or compare_node.op != "call_function"
        or len(compare_node.args) != 2
    ):
        return None
    compare_target = compare_node.target
    compares = {
        torch.ops.aten.gt.Tensor: operator.gt,
        torch.ops.aten.lt.Tensor: operator.lt,
        torch.ops.aten.ge.Tensor: operator.ge,
        torch.ops.aten.le.Tensor: operator.le,
    }
    if compare_target not in compares:
        return None
    compare = compares[compare_target]

    placeholders = list(helper_graph_info.graph.find_nodes(op="placeholder"))
    if len(placeholders) != 4:
        return None
    left_value, left_index, right_value, right_index = placeholders
    if value_where_node.args[1:] not in {
        (right_value, left_value),
        (left_value, right_value),
    }:
        return None
    if index_where_node.args[1:] not in {
        (right_index, left_index),
        (left_index, right_index),
    }:
        return None
    if value_where_node.args[1:] == (right_value, left_value):
        choose_right_when_true = True
    elif value_where_node.args[1:] == (left_value, right_value):
        choose_right_when_true = False
    else:
        return None
    expected_index_branches = (
        (right_index, left_index)
        if choose_right_when_true
        else (left_index, right_index)
    )
    if index_where_node.args[1:] != expected_index_branches:
        return None

    compare_lhs, compare_rhs = compare_node.args
    if compare_lhs not in (left_value, right_value):
        return None
    if compare_rhs not in (left_value, right_value):
        return None
    if compare_lhs is compare_rhs:
        return None

    def keeps_right(left: int, right: int) -> bool:
        lhs = left if compare_lhs is left_value else right
        rhs = left if compare_rhs is left_value else right
        return compare(lhs, rhs) == choose_right_when_true

    tie_keeps_right = keeps_right(0, 0)
    if keeps_right(0, 1) and not keeps_right(1, 0):
        return _ArgReduce("argmax", tie_keeps_right, choose_right_when_true)
    if keeps_right(1, 0) and not keeps_right(0, 1):
        return _ArgReduce("argmin", tie_keeps_right, choose_right_when_true)
    return None


def _dim_reduction_strategy(
    state: CodegenState, fake_input: torch.Tensor, dim: int
) -> ReductionStrategy:
    """The strategy an aten reduction over ``dim`` of ``fake_input`` uses."""
    from ..compile_environment import CompileEnvironment
    from ..reduction_strategy import BlockReductionStrategy

    env = CompileEnvironment.current()
    block_id = env.resolve_block_id(fake_input.size(dim))
    if block_id is None:
        raise exc.BackendUnsupported(
            "cute", "hl.reduce over a dim that is not a tile or reduction dim"
        )
    if env.block_sizes[block_id].reduction:
        strategy = state.device_function.tile_strategy.get_reduction_strategy(block_id)
    else:
        strategy = BlockReductionStrategy(state, block_id)
    env.backend.validate_reduction_input(strategy.block_index, fake_input)
    return strategy


def _reduce_along(
    state: CodegenState,
    value: ast.AST,
    reduction_type: str,
    dims: list[int],
    fake_input: torch.Tensor,
    prefix: str,
    *,
    filled: bool,
) -> ast.AST:
    """Reduce ``value`` over ``dims`` with the strategies that own them.

    Each dim goes through the strategy an aten reduction over it uses
    (``ReductionLowering.codegen``): a block wider than a warp combines its
    warps' partials through shared memory, which a bare warp reduction does
    not.  Several dims (``dim=None``) reduce one at a time, innermost first.
    With ``filled``, the input's lanes past each padded ``hl.arange`` it reads
    hold hl.reduce's ``other`` already (``_fill_padded_range_lanes``) and are
    reduced as elements; otherwise each reduction gives the lanes past the
    padded ranges the reduction reads its identity.
    """
    from ..compile_environment import CompileEnvironment
    from .reduction_emitter import CutePersistentReductionEmitter

    env = CompileEnvironment.current()
    for dim in sorted(dims, reverse=True):
        strategy = _dim_reduction_strategy(state, fake_input, dim)
        if (emitter := strategy.emitter) is not None:
            emitter.mark_cross_block_vec_lanes(state)
        with env.fake_mode:
            fake_output = _fake_reduce_tensor(fake_input, dim, keep_dims=False)
        input_name = state.codegen.lift(value, dce=True, prefix=prefix).id
        input_name = env.backend.numeric_reduction_operand(
            input_name, fake_input.dtype, state.device_function
        )
        persistent = isinstance(emitter, CutePersistentReductionEmitter)
        if persistent:
            emitter.padded_range_filled = filled
        try:
            value = env.backend.cast_ast(
                strategy.codegen_reduction(
                    state, input_name, reduction_type, dim, fake_input, fake_output
                ),
                fake_output.dtype,
            )
        finally:
            if persistent:
                emitter.padded_range_filled = False
        fake_input = fake_output
    return value


def _fill_padded_range_lanes(
    state: CodegenState,
    value: ast.AST,
    input_node: object,
    dims: list[int],
    fake_input: torch.Tensor,
    other: float | bool | None,
    dtype: torch.dtype,
    prefix: str,
) -> ast.AST | None:
    """``value``, the hl.reduce input ``input_node``, with hl.reduce's
    ``other`` in the lanes past the padded ranges it reads on the reduced
    ``dims``' lanes, in ``dtype``, for ``_reduce_along(..., filled=True)``:
    hl.reduce's value for masked and padded elements, as Triton masks each
    input before ``tl.reduce``.  Another input of a tuple, a full row beside
    the range, keeps its lanes.

    The lanes are filled on every reduced dim before the first reduction: a
    lane past a range on one dim is a padding element whatever its other
    indices, so a padded row of an outer dim counts ``other`` once per lane,
    not once.  None where the input reads no padded range on the reduced
    dims' lanes, or the value of its masked lanes is unknown (``other``
    None): then each reduction gives those lanes its identity.
    """
    from ..ast_extension import expr_from_string
    from .iota_utils import cute_padded_range_length
    from .reduction_emitter import CutePersistentReductionEmitter
    from .reduction_emitter import select_past_padded_ranges

    if other is None or not isinstance(input_node, torch.fx.Node):
        return None
    assert state.fx_node is not None
    ranges: list[tuple[str, int]] = []
    for dim in dims:
        strategy = _dim_reduction_strategy(state, fake_input, dim)
        if not isinstance(strategy.emitter, CutePersistentReductionEmitter):
            continue
        length = cute_padded_range_length(
            state.codegen, state.fx_node, strategy.block_index, [input_node]
        )
        if length is not None:
            ranges.append((strategy.index_var(strategy.block_index), length))
    if not ranges:
        return None
    input_name = state.codegen.lift(value, dce=True, prefix=prefix).id
    return expr_from_string(
        select_past_padded_ranges(state, input_name, ranges, other, dtype)
    )


def _reduce_input(
    state: CodegenState,
    value: ast.AST,
    input_node: object,
    reduction_type: str,
    dims: list[int],
    fake_input: torch.Tensor,
    prefix: str,
) -> ast.AST:
    """``_reduce_along`` of the hl.reduce input ``input_node``, rendered as
    ``value``, whose masked and padded elements take its ``other``."""
    from ..reduction_strategy import reduction_acc_dtype

    other = _reduce_other(input_node)
    filled = _fill_padded_range_lanes(
        state,
        value,
        input_node,
        dims,
        fake_input,
        other,
        reduction_acc_dtype(reduction_type, fake_input, fake_input),
        prefix,
    )
    # With ``other`` known, this input's padding is decided here, also when
    # it reads no padded range while another input of the tuple does.
    return _reduce_along(
        state,
        value if filled is None else filled,
        reduction_type,
        dims,
        fake_input,
        prefix,
        filled=other is not None and isinstance(input_node, torch.fx.Node),
    )


def _reduce_other(node: object) -> float | bool | None:
    """hl.reduce's ``other`` for the input ``node``: its ``_mask_to``'s, or,
    where ``remove_unnecessary_masking`` dropped that mask, the value its
    masked lanes hold already (None when unknown)."""
    from ...language._tracing_ops import _mask_to
    from ..node_masking import cached_masked_value

    assert isinstance(node, torch.fx.Node)
    if node.target is _mask_to:
        other = node.args[1]
        assert isinstance(other, (int, float, bool))
        return other
    return cached_masked_value(node)


def rolls_user_reduction(device_ir: DeviceIR, node: torch.fx.Node) -> bool:
    """Whether the ``hl.reduce`` node ``node`` combines with a function of
    the user's own, which a reduction loop folds lane by lane
    (``_fold_custom_reduce``).  A built-in combine becomes the aten reduction
    it names and an arg-reduction keeps its own lowering."""
    graph_id = node.args[0]
    assert isinstance(graph_id, int)
    return has_custom_combine(node, device_ir.graphs[graph_id])


def has_custom_combine(node: torch.fx.Node, helper_graph_info: object) -> bool:
    """Whether the ``hl.reduce`` node ``node``, whose combine graph is
    ``helper_graph_info``, is neither a built-in reduction nor an
    arg-reduction."""
    from ..device_ir import HelperFunctionGraphInfo

    if not isinstance(helper_graph_info, HelperFunctionGraphInfo):
        return False
    inputs = node.args[1]
    if not node.args[4]:
        return _builtin_reduction_type(helper_graph_info) is None
    return (
        isinstance(inputs, (tuple, list))
        and _tuple_builtin_reduction_types(helper_graph_info, len(inputs)) is None
        and _tuple_argreduce_type(helper_graph_info) is None
    )


def _inline_combine(
    state: CodegenState,
    helper_graph_info: HelperFunctionGraphInfo,
    left: list[str],
    right: list[str],
    fake_inputs: list[torch.Tensor],
) -> list[str]:
    """Names holding the user's combine of the values named ``left`` and
    ``right``, each in its input's dtype; the combine's statements go to the
    statement list that is current.

    A combine whose result has another dtype than its input is refused: the
    fold keeps its accumulators in the input's dtype, so it would round each
    step where the reference carries the combine's own result through the
    fold and rounds once, at the store (a bf16 row ``256, 1, 1`` under
    ``a.float() + b.float()``: 258 there, 256 with a cast per step)."""
    from ..ast_extension import expr_from_string
    from ..compile_environment import CompileEnvironment
    from ..inductor_lowering import codegen_call_with_graph

    backend = CompileEnvironment.current().backend
    results = codegen_call_with_graph(
        state.codegen,
        helper_graph_info.graph,
        [expr_from_string(name) for name in (*left, *right)],
        copy_named_args=False,
    )
    (output,) = helper_graph_info.graph.find_nodes(op="output")
    outputs = output.args[0]
    if not isinstance(outputs, (tuple, list)):
        outputs = [outputs]
    if isinstance(results, ast.AST):
        results = [results]
    elif len(results) == 1 and isinstance(results[0], (tuple, list)):
        results = [*results[0]]
    if len(results) != len(fake_inputs) or len(outputs) != len(fake_inputs):
        raise exc.BackendUnsupported(
            "cute", "hl.reduce combine function that returns another arity"
        )
    names = []
    for result, out, fake in zip(results, outputs, fake_inputs, strict=True):
        if not isinstance(result, ast.AST):
            # A combine that returns a constant, or one of its operands.
            result = expr_from_string(repr(result))
        if not isinstance(out, torch.fx.Node):
            result = backend.cast_ast(result, fake.dtype)
        elif out.meta["val"].dtype != fake.dtype:
            raise exc.BackendUnsupported(
                "cute",
                "hl.reduce custom combine function whose result is "
                f"{out.meta['val'].dtype} for an input of {fake.dtype}",
            )
        names.append(state.codegen.lift(result, dce=True, prefix="reduce_combined").id)
    return names


def _join_thread_group(
    state: CodegenState,
    helper_graph_info: HelperFunctionGraphInfo,
    accs: list[str],
    seen: str,
    fake_inputs: list[torch.Tensor],
    name: str,
    *,
    axis: int,
    pre: int,
    threads: int,
) -> list[ast.AST]:
    """The statements that join the values named ``accs`` of the ``threads``
    lanes of a reduction's thread group, the threads of launch axis ``axis``,
    ``pre`` lanes apart in one warp, with the user's combine: afterwards
    every lane of the group holds the reduction of the lanes whose ``seen``
    holds, in ``accs``, and whether any did, in ``seen``.

    One butterfly stage per doubling, the lane with the lower index as the
    combine's left operand in both lanes of a pair, so that both compute the
    same bits whatever the combine does with its operands' order.  A lane's
    place in its group is its thread index on ``axis`` (the lanes below the
    axis fill ``pre`` and the group one warp, ``_check_warp_group``, so that
    is ``lane_idx() // pre`` modulo ``threads``).  Read from the axis, it
    keeps the axis in the launch, which drops a thread axis that no
    statement reads (``CuteBackend.launcher_keyword_args``): an operand that
    is broadcast along the reduced dim reads it nowhere else, and the
    shuffles would then join the lanes of other rows.

    Not inside a branch or a while loop that a thread decides for itself
    (``divergent_control_flow_depth``): the shuffles name every lane of
    the warp, and the lanes that skip the branch never reach them
    (KNOWN_GAPS.md, cute-cross-thread-reduction-under-a-per-thread-branch,
    for the built-in reductions, which are not refused).
    """
    from ..ast_extension import statement_from_string

    if state.codegen.divergent_control_flow_depth > 0:
        raise exc.BackendUnsupported(
            "cute",
            "hl.reduce custom combine function inside a branch or while "
            f"loop: the warp shuffles that join its {threads} lanes cannot "
            "be placed where a thread of the warp may skip them",
        )
    fn = state.device_function
    statements: list[ast.AST] = []

    def emit(text: str) -> None:
        statements.append(statement_from_string(text))

    lane = fn.new_var(f"{name}_lane", dce=True)
    emit(f"{lane} = cutlass.Int32(cute.arch.thread_idx()[{axis}])")
    seen_lanes = fn.new_var(f"{name}_seen_lanes", dce=True)
    emit(f"{seen_lanes} = cutlass.Int32(1) if {seen} else cutlass.Int32(0)")
    stride = pre
    while stride < pre * threads:
        others = [fn.new_var(f"{name}_other", dce=True) for _ in accs]
        for other, acc in zip(others, accs, strict=True):
            emit(f"{other} = cute.arch.shuffle_sync_bfly({acc}, {stride})")
        other_seen = fn.new_var(f"{name}_other_seen", dce=True)
        emit(f"{other_seen} = cute.arch.shuffle_sync_bfly({seen_lanes}, {stride})")
        is_left = fn.new_var(f"{name}_is_left", dce=True)
        emit(f"{is_left} = ({lane} // {stride // pre}) % 2 == 0")
        lefts = [fn.new_var(f"{name}_left", dce=True) for _ in accs]
        rights = [fn.new_var(f"{name}_right", dce=True) for _ in accs]
        for left, right, acc, other in zip(lefts, rights, accs, others, strict=True):
            emit(f"{left} = {acc} if {is_left} else {other}")
            emit(f"{right} = {other} if {is_left} else {acc}")
        with state.codegen.set_statements(statements):
            joined = _inline_combine(
                state, helper_graph_info, lefts, rights, fake_inputs
            )
        for acc, other, value in zip(accs, others, joined, strict=True):
            emit(
                f"{acc} = ({value}) if ({seen_lanes} != 0 and {other_seen} != 0) "
                f"else (({acc}) if {seen_lanes} != 0 else ({other}))"
            )
        emit(f"{seen_lanes} = {seen_lanes} | {other_seen}")
        stride *= 2
    emit(f"{seen} = {seen_lanes} != 0")
    return statements


def _check_warp_group(what: str, pre: int, threads: int) -> None:
    """Refuse a thread group ``_join_thread_group`` cannot join."""
    if pre * threads > 32 or threads & (threads - 1) or pre & (pre - 1):
        raise exc.BackendUnsupported(
            "cute",
            f"hl.reduce custom combine function over {what}: {threads} lanes, "
            f"{pre} apart, are not a thread group of one warp",
        )


def _fold_custom_reduce(
    state: CodegenState,
    helper_graph_info: HelperFunctionGraphInfo,
    values: list[ast.AST],
    fake_inputs: list[torch.Tensor],
    input_nodes: list[object],
    dims: list[int],
) -> list[ast.AST]:
    """``hl.reduce`` with a combine function of the user's own: one result
    per input.

    In a rolled reduction loop every thread folds the elements its lanes
    walk into accumulators of its own, one per input, starting from its
    first element (the combine need not have an identity), and the threads
    of the reduction's group then join theirs through warp shuffles
    (``_join_thread_group``).  A persistent reduction with one element per
    thread only joins.  Elements past the reduced extent are not folded:
    that is ``hl.reduce``'s reference result, which the padded lanes of
    Triton's reduction also give when ``other`` is the combine's identity.

    A tile's dim, where the tile's loop does nothing but fold its tiles'
    reductions into carried values with this combine, is folded with the
    loop as one reduction (``carried_fold_lowering``).  Any other tile's dim
    holds one element a trip (``pin_custom_reduce_tiles``), so its reduction
    is that element, and the statements around the call fold the trips: the
    tile loop walks the elements in order, one fold each.
    """
    from ..ast_extension import expr_from_string
    from ..ast_extension import statement_from_string
    from ..compile_environment import CompileEnvironment
    from ..reduction_strategy import BlockReductionStrategy
    from ..reduction_strategy import LoopedReductionStrategy
    from ..reduction_strategy import PersistentReductionStrategy
    from ..tile_strategy import DeviceLoopState
    from .iota_utils import cute_padded_range_length
    from .reduction_emitter import CuteLoopedReductionEmitter
    from .reduction_emitter import CutePersistentReductionEmitter

    if len(dims) != 1:
        raise exc.BackendUnsupported(
            "cute", "hl.reduce custom combine function over several dims"
        )
    (dim,) = dims
    for fake in fake_inputs:
        if fake.dtype in (torch.float4_e2m1fn_x2, torch.float8_e4m3fn):
            # An element of these dtypes loads as its raw ``cutlass.Uint8``
            # byte (``memory_access._cute_scalar_storage_dtype``).  Packed
            # bytes only move (``packed_values``), and the cast below would
            # convert an fp8 byte as the integer it is (``0x38``, 1.0, to
            # 56): the fold's accumulators, selects and warp shuffles were
            # never run on either, so the backend still reduces them with
            # the functions it knows alone.
            raise exc.BackendUnsupported(
                "cute",
                "hl.reduce custom combine function over "
                f"{str(fake.dtype).removeprefix('torch.')} elements",
            )
    env = CompileEnvironment.current()
    backend = env.backend
    values = [
        backend.cast_ast(value, fake.dtype)
        for value, fake in zip(values, fake_inputs, strict=True)
    ]
    size = fake_inputs[0].size(dim)
    if env.resolve_block_id(size) is None and isinstance(size, int) and size == 1:
        # One element: the fold of its first element.
        return values
    strategy = _dim_reduction_strategy(state, fake_inputs[0], dim)
    emitter = strategy.emitter
    if emitter is not None:
        emitter.mark_cross_block_vec_lanes(state)
        emitter.record_axis_branch_path(state)
    fn = strategy.fn
    assert state.fx_node is not None
    name = state.fx_node.name
    value_names = [
        state.codegen.lift(value, dce=True, prefix=f"reduce_input_{i}").id
        for i, value in enumerate(values)
    ]
    mask = strategy.mask_var(strategy.block_index)
    threads = strategy._reduction_thread_count()
    if isinstance(strategy, BlockReductionStrategy):
        from . import carried_fold_lowering

        if (fold := carried_fold_lowering.active_plan(state)) is not None:
            # The loop folds its tiles' reductions into carried values with
            # this combine: the whole loop is one reduction.
            return carried_fold_lowering.lower_reduction(
                fold, state, helper_graph_info, value_names, fake_inputs, strategy, mask
            )
        if (
            fn.resolved_block_size(strategy.block_index) != 1
            or threads > 1
            or strategy._reduction_block_has_lane_loops()
            or strategy._reduction_block_in_device_lane_loop()
        ):
            raise exc.BackendUnsupported(
                "cute",
                "hl.reduce custom combine function over a tile's dim that "
                "holds several elements a trip",
            )
        if mask is None:
            return [expr_from_string(value) for value in value_names]
        # A trip past the tile's extent reduces nothing: ``other``, as an
        # empty reduction returns.
        results = []
        for value, fake, node in zip(
            value_names, fake_inputs, input_nodes, strict=True
        ):
            other = _reduce_other(node)
            empty = backend.cast_expr(
                constant_repr(0 if other is None else other),
                backend.dtype_str(fake.dtype),
            )
            results.append(expr_from_string(f"({value}) if {mask} else ({empty})"))
        return results
    accs = [fn.new_var(f"{name}_acc", dce=True) for _ in values]
    seen = fn.new_var(f"{name}_seen", dce=True)
    reduce_axis = strategy._get_thread_axis() if threads > 1 else 0

    if isinstance(strategy, PersistentReductionStrategy) and isinstance(
        emitter, CutePersistentReductionEmitter
    ):
        # One element per thread: join the group's elements.
        if strategy._synthetic_cute_lane_var is not None:
            raise exc.BackendUnsupported(
                "cute",
                "hl.reduce custom combine function over a persistent "
                "reduction split across per-thread lanes",
            )
        in_range = [] if mask is None else [mask]
        length = cute_padded_range_length(
            state.codegen, state.fx_node, strategy.block_index
        )
        if length is not None:
            in_range.append(f"({strategy.index_var(strategy.block_index)}) < {length}")
        for acc, value in zip(accs, value_names, strict=True):
            state.add_statement(f"{acc} = {value}")
        state.add_statement(
            f"{seen} = " + (" and ".join(in_range) if in_range else "True")
        )
        if threads > 1:
            axis_sizes = emitter._live_thread_axis_sizes(state)
            pre = 1
            for axis in range(reduce_axis):
                pre *= axis_sizes.get(axis, 1)
            planned_dims = strategy._planned_thread_dims()
            if any(
                axis_sizes.get(axis, 1) != planned_dims[axis]
                for axis in range(reduce_axis + 1)
            ):
                raise exc.BackendUnsupported(
                    "cute",
                    "hl.reduce custom combine function over a persistent "
                    f"reduction whose thread group the launch {planned_dims} "
                    "does not prove",
                )
            if axis_sizes.get(reduce_axis, 1) != threads:
                # Roots share the widest launch: on an axis that another
                # root's reduction made wider than this row, the lanes past
                # the group would load past the row, join among themselves
                # and store beside the row's result. (The guard of the
                # built-in reductions, ``_reject_multi_root_reduction_surplus``,
                # reads ``ReductionLowering`` nodes; this one is an API op.)
                raise exc.BackendUnsupported(
                    "cute",
                    "hl.reduce custom combine function over a persistent "
                    f"reduction of {threads} threads on a launch axis of "
                    f"{axis_sizes.get(reduce_axis, 1)}: its surplus lanes "
                    "would read past the row",
                )
            _check_warp_group("a persistent reduction", pre, threads)
            for statement in _join_thread_group(
                state,
                helper_graph_info,
                accs,
                seen,
                fake_inputs,
                name,
                axis=reduce_axis,
                pre=pre,
                threads=threads,
            ):
                state.add_statement(statement)
        return [expr_from_string(acc) for acc in accs]

    if not isinstance(strategy, LoopedReductionStrategy) or not isinstance(
        emitter, CuteLoopedReductionEmitter
    ):
        raise exc.BackendUnsupported(
            "cute",
            "hl.reduce custom combine function over a dim that is neither a "
            "reduction's nor a tile's",
        )
    device_loop = state.codegen.active_device_loops[strategy.block_index][-1]
    assert isinstance(device_loop, DeviceLoopState)
    for acc, fake, node in zip(accs, fake_inputs, input_nodes, strict=True):
        # An empty reduction returns ``other``, as the reference does.
        other = _reduce_other(node)
        initial = backend.cast_expr(
            constant_repr(0 if other is None else other), backend.dtype_str(fake.dtype)
        )
        device_loop.outer_prefix.append(statement_from_string(f"{acc} = {initial}"))
    device_loop.outer_prefix.append(
        statement_from_string(f"{seen} = cutlass.Boolean(False)")
    )

    # The fold of one lane's element.
    combined = _inline_combine(state, helper_graph_info, accs, value_names, fake_inputs)
    folded = []
    for acc, value, joined in zip(accs, value_names, combined, strict=True):
        expr = f"({joined}) if {seen} else ({value})"
        if mask is not None:
            expr = f"({expr}) if {mask} else ({acc})"
        folded.append(
            state.codegen.lift(
                expr_from_string(expr), dce=True, prefix="reduce_folded"
            ).id
        )
    for acc, value in zip(accs, folded, strict=True):
        state.add_statement(f"{acc} = {value}")
    state.add_statement(
        f"{seen} = cutlass.Boolean(True)"
        if mask is None
        else f"{seen} = cutlass.Boolean(True) if {mask} else {seen}"
    )

    if threads > 1:
        pre, axis_sizes = emitter._cute_lanes_below_reduce_axis(state, device_loop)
        if (
            strategy._cute_rolled_cluster_n > 1
            or axis_sizes.get(reduce_axis, threads) != threads
        ):
            raise exc.BackendUnsupported(
                "cute",
                "hl.reduce custom combine function over a rolled reduction "
                "that shares its thread axis or spans a cluster",
            )
        _check_warp_group("a rolled reduction", pre, threads)
        device_loop.outer_suffix.extend(
            _join_thread_group(
                state,
                helper_graph_info,
                accs,
                seen,
                fake_inputs,
                name,
                axis=reduce_axis,
                pre=pre,
                threads=threads,
            )
        )
    results = [fn.new_var(name, dce=True) for _ in values]
    for result, acc in zip(results, accs, strict=True):
        device_loop.outer_suffix.append(statement_from_string(f"{result} = {acc}"))
    return [expr_from_string(result) for result in results]


@_decorators.codegen(_reduce, "cute")
def _(state: CodegenState) -> ast.AST | list[ast.AST]:
    from ..ast_extension import expr_from_string
    from ..compile_environment import CompileEnvironment
    from .reduction_emitter import CutePersistentReductionEmitter

    combine_graph_id = cast("int", state.proxy_arg(0))
    dim = state.proxy_arg(2)
    is_tuple_input = bool(state.proxy_arg(4))
    proxy_input = state.proxy_arg(1)
    first_input = state.proxy_tensor_arg(1)
    dims = [*range(first_input.ndim)] if dim is None else [cast("int", dim)]

    if not is_tuple_input:
        reduction_type = _infer_builtin_reduction_type_for_cute(state, combine_graph_id)
        assert state.fx_node is not None
        if reduction_type is None:
            (result,) = _fold_custom_reduce(
                state,
                _get_helper_graph_info(state, combine_graph_id),
                [state.ast_arg(1)],
                [first_input],
                [state.fx_node.args[1]],
                dims,
            )
            return result
        return _reduce_input(
            state,
            state.ast_arg(1),
            state.fx_node.args[1],
            reduction_type,
            dims,
            first_input,
            "reduce_input",
        )

    ast_input = state.ast_args[1]
    if not isinstance(proxy_input, (tuple, list)) or not isinstance(
        ast_input, (tuple, list)
    ):
        raise exc.BackendUnsupported("cute", "hl.reduce tuple inputs")
    tuple_arity = len(proxy_input)
    if len(ast_input) != tuple_arity:
        raise exc.BackendUnsupported("cute", "hl.reduce tuple inputs")

    if reduction_types := _infer_tuple_builtin_reduction_types_for_cute(
        state, combine_graph_id, tuple_arity
    ):
        assert state.fx_node is not None
        input_nodes = state.fx_node.args[1]
        assert isinstance(input_nodes, (tuple, list))
        result_exprs: list[ast.AST] = []
        for i, reduction_type in enumerate(reduction_types):
            input_node = ast_input[i]
            assert isinstance(input_node, ast.AST), input_node
            result_exprs.append(
                _reduce_input(
                    state,
                    input_node,
                    input_nodes[i],
                    reduction_type,
                    dims,
                    proxy_input[i],
                    f"reduce_input_{i}",
                )
            )
        return result_exprs

    argreduce = _infer_tuple_argreduce_type_for_cute(state, combine_graph_id)
    if argreduce is None:
        assert state.fx_node is not None
        input_nodes = state.fx_node.args[1]
        assert isinstance(input_nodes, (tuple, list))
        if not all(isinstance(value, ast.AST) for value in ast_input) or not all(
            isinstance(fake, torch.Tensor) for fake in proxy_input
        ):
            raise exc.BackendUnsupported("cute", "hl.reduce tuple inputs")
        helper_graph_info = _get_helper_graph_info(state, combine_graph_id)
        if helper_graph_info.layouts_differ:
            # The compiled graph took the operands' elements where the
            # reference hands the callback two tuples: its fold could
            # return another result (KNOWN_GAPS.md,
            # ambiguous-multi-input-reduction-callback).
            raise exc.BackendUnsupported(
                "cute",
                "hl.reduce custom combine function that the reference mode "
                "calls with two tuples and the compiled mode with their "
                "elements; make the parameters behind the operands "
                "keyword-only",
            )
        return _fold_custom_reduce(
            state,
            helper_graph_info,
            [*ast_input],
            [*proxy_input],
            [*input_nodes],
            dims,
        )
    if tuple_arity != 2:
        raise exc.BackendUnsupported(
            "cute",
            "hl.reduce tuple arg-reductions require 2 tuple elements",
        )
    if not isinstance(proxy_input[0], torch.Tensor) or not isinstance(
        proxy_input[1], torch.Tensor
    ):
        raise exc.BackendUnsupported("cute", "hl.reduce tuple arg-reduction inputs")
    if not isinstance(ast_input[0], ast.AST) or not isinstance(ast_input[1], ast.AST):
        raise exc.BackendUnsupported("cute", "hl.reduce tuple arg-reduction inputs")
    if len(dims) != 1:
        raise exc.BackendUnsupported(
            "cute", "hl.reduce tuple arg-reduction over several dims"
        )
    (dim_int,) = dims

    env = CompileEnvironment.current()
    backend = env.backend
    value_dtype = proxy_input[0].dtype
    index_dtype = proxy_input[1].dtype
    # Each input's lanes past a padded range take its half of the ``other``
    # pair and fold as elements, as on Triton, where both halves are known.
    assert state.fx_node is not None
    input_nodes = state.fx_node.args[1]
    assert isinstance(input_nodes, (tuple, list))
    other_value = _reduce_other(input_nodes[0])
    other_index = _reduce_other(input_nodes[1])
    value_ast = None
    index_ast = None
    if other_value is not None and other_index is not None:
        value_ast = _fill_padded_range_lanes(
            state,
            ast_input[0],
            input_nodes[0],
            dims,
            proxy_input[0],
            other_value,
            value_dtype,
            "reduce_value",
        )
        index_ast = _fill_padded_range_lanes(
            state,
            ast_input[1],
            input_nodes[1],
            dims,
            proxy_input[1],
            other_index,
            index_dtype,
            "reduce_index",
        )
    filled = other_value is not None and other_index is not None
    value_name = state.codegen.lift(
        ast_input[0] if value_ast is None else value_ast,
        dce=True,
        prefix="reduce_value",
    ).id
    index_name = state.codegen.lift(
        ast_input[1] if index_ast is None else index_ast,
        dce=True,
        prefix="reduce_index",
    ).id
    value_reduction = "max" if argreduce.reduction_type == "argmax" else "min"
    strategy = _dim_reduction_strategy(state, proxy_input[0], dim_int)
    mask = strategy.mask_var(strategy.block_index)
    int32 = backend.index_type_str(torch.int32)
    position = backend.cast_expr(strategy.argreduce_position_var(), int32)
    if (
        filled
        and mask is not None
        and not env.block_sizes[strategy.block_index].reduction
    ):
        # The value reduction includes the tile's explicit padding. Its
        # position and NaN reductions must include those same lanes or a
        # winning fill has no position and returns the index sentinel.
        # The positions are relative to the tile, even on a later block.
        width = state.device_function.resolved_block_size(strategy.block_index)
        if type(width) is int:
            mask = f"({position} < {width})"
    elif (
        filled
        and isinstance(strategy.emitter, CutePersistentReductionEmitter)
        and strategy.emitter.computed_extent
    ):
        # A computed row's winning fill can be anywhere in the current
        # bucket, including on a thread outside the unpadded tensor.
        padded = strategy.block_size_var(strategy.block_index)
        assert padded is not None
        mask = f"({position} < {padded})"
    with env.fake_mode:
        fake_positions = torch.empty_like(proxy_input[0], dtype=torch.int32)

    def constant(value: float, dtype: torch.dtype) -> str:
        return backend.cast_expr(constant_repr(value), backend.dtype_str(dtype))

    def identity(reduction_type: str, dtype: torch.dtype) -> str:
        value = ir.Reduction.default_accumulator(reduction_type, dtype)
        assert isinstance(value, (float, int))
        return constant(value, dtype)

    def select_in_range(condition: str | None, value: str, otherwise: str) -> str:
        conditions = [c for c in (condition, mask) if c is not None]
        if not conditions:
            return value
        return f"({value}) if ({' and '.join(conditions)}) else ({otherwise})"

    def reduce(expr: str, reduction_type: str, fake: torch.Tensor, prefix: str) -> str:
        reduced = _reduce_along(
            state,
            expr_from_string(expr),
            reduction_type,
            dims,
            fake,
            f"{prefix}_input",
            filled=filled,
        )
        return state.codegen.lift(reduced, dce=True, prefix=prefix).id

    # Emulate the left fold over the elements (``hl.reduce``'s reference
    # order): find the position of the element it ends on, then take that
    # element's index operand (which need not increase with the position).
    # Without NaNs that is the first element holding the extreme value, or
    # the last one when a tie keeps the right operand.
    int32_max = backend.cast_expr(repr(torch.iinfo(torch.int32).max), int32)
    minus_one = backend.cast_expr("-1", int32)
    no_position = minus_one if argreduce.tie_keeps_right else int32_max
    value_input = value_name
    # Where the fold ends if it ends on a NaN, and (when the fold keeps the
    # right operand of a NaN comparison) the elements after the last NaN.
    nan_position: str | None = None
    after_nan: str | None = None
    if value_dtype.is_floating_point:
        is_nan = f"(({value_name}) != ({value_name}))"
        value_identity = identity(value_reduction, value_dtype)
        if argreduce.nan_keeps_left:
            # A NaN accumulator is kept to the end and a NaN right operand is
            # skipped: the fold ends on the first element if it is a NaN, and
            # otherwise on an element that is not.  Only the first element's
            # NaN reaches the value reduction, which propagates it.
            if env.block_sizes[strategy.block_index].reduction:
                nan_position = backend.cast_expr("0", int32)
            else:
                nan_position = reduce(
                    select_in_range(None, position, int32_max),
                    "min",
                    fake_positions,
                    "first_position",
                )
            value_input = (
                f"({value_identity}) if ({is_nan} and {position} != {nan_position}) "
                f"else ({value_name})"
            )
        else:
            # A NaN right operand replaces the accumulator and the next
            # element replaces a NaN accumulator: the fold restarts after the
            # last NaN, and ends on it when no element follows.
            nan_position = reduce(
                select_in_range(is_nan, position, minus_one),
                "max",
                fake_positions,
                "last_nan",
            )
            after_nan = f"({position} > ({nan_position}))"
            value_input = f"({value_name}) if {after_nan} else ({value_identity})"
    reduced_value = reduce(
        value_input, value_reduction, proxy_input[0], "reduced_value"
    )
    holds = f"(({value_name}) == ({reduced_value}))"
    if after_nan is not None:
        holds = f"{holds} and {after_nan}"
    chosen = reduce(
        select_in_range(holds, position, no_position),
        "max" if argreduce.tie_keeps_right else "min",
        fake_positions,
        "reduced_position",
    )
    result_value = reduced_value
    if nan_position is not None:
        if after_nan is None:
            ends_on_nan = f"(({reduced_value}) != ({reduced_value}))"
        else:
            # No element after the last NaN.
            ends_on_nan = f"(({chosen}) == ({no_position}))"
            nan = constant(float("nan"), value_dtype)
            result_value = f"({nan}) if {ends_on_nan} else ({reduced_value})"
        chosen = state.codegen.lift(
            expr_from_string(f"({nan_position}) if {ends_on_nan} else ({chosen})"),
            dce=True,
            prefix="fold_position",
        ).id
    reduced_index = _reduce_along(
        state,
        expr_from_string(
            f"({index_name}) if ({position} == {chosen}) "
            f"else ({identity('min', index_dtype)})"
        ),
        "min",
        dims,
        proxy_input[1],
        "reduce_index_candidate",
        filled=filled,
    )
    return [expr_from_string(result_value), reduced_index]
