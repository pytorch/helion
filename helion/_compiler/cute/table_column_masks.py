"""Capture the logical column of a mask used by a serial pointer-table copy."""

from __future__ import annotations

import ast
import copy
from typing import TYPE_CHECKING
from typing import cast

import torch

from ...language._tracing_ops import _new_var
from ...language.creation_ops import full
from ...language.memory_ops import load
from ...language.memory_ops import store
from ...language.view_ops import subscript
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..aten_lowering import AtenLowering
from ..compile_environment import CompileEnvironment
from ..indexing_strategy import is_block_size_index
from ..inductor_lowering import PointwiseLowering
from .emitters.memory_access import _cute_index_exprs
from .emitters.memory_access import _cute_scalar_load_expr
from .emitters.memory_access import _cute_scalar_storage_dtype
from .emitters.memory_access import numeric_tensor_index
from .state import CUTE_MASK_COLUMN_VALUES
from .state import cute_codegen_state

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..generate_ast import GenerateAST
    from ..inductor_lowering import CodegenState
    from ..inductor_lowering import GraphInterpreter

_MEMBER_COLUMN = "cute_member_mask_column"
_INVARIANT = "cute_member_mask_column_invariant"

_VIEWS = {
    _new_var,
    subscript,
    torch.ops.aten.alias.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.permute.default,
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
}


def column_axis(member: torch.fx.Node) -> int | None:
    """The axis of the mask corresponding to the second pointer-table dimension."""
    mask = member.args[2] if len(member.args) > 2 else None
    if not isinstance(mask, torch.fx.Node) or member.meta.get(_INVARIANT):
        return None
    value, result = mask.meta.get("val"), member.meta.get("val")
    if not isinstance(value, torch.Tensor) or not isinstance(result, torch.Tensor):
        return None
    axis = value.ndim - result.ndim + 1
    env = CompileEnvironment.current()
    if (
        axis < 0
        or env.known_equal(value.shape[axis], 1)
        or env.known_equal(value.stride(axis), 0)
    ):
        return None
    return axis


def _inputs(
    node: torch.fx.Node, axis: int
) -> list[tuple[torch.fx.Node, int | None]] | None:
    """Map a logical output column back to each operand of an elementwise op or view."""
    env = CompileEnvironment.current()
    result = node.meta["val"]
    lowering = node.meta.get("lowering")
    if node.target in _VIEWS:
        source = node.args[0]
        if not isinstance(source, torch.fx.Node) or not isinstance(
            value := source.meta.get("val"), torch.Tensor
        ):
            return None
        if node.target is subscript:
            slots = node.args[1]
            if not isinstance(slots, (tuple, list)):
                return None
            dims: list[int | None] = []
            operand_dim = 0
            for slot in slots:
                if slot is None:
                    dims.append(None)
                elif isinstance(slot, slice) and slot == slice(None):
                    dims.append(operand_dim)
                    operand_dim += 1
                elif isinstance(slot, int):
                    operand_dim += 1
                else:
                    return None
            dims.extend(range(operand_dim, value.ndim))
            return [(source, dims[axis])] if axis < len(dims) else None
        if node.target is torch.ops.aten.expand.default:
            axes = [axis - result.ndim + value.ndim]
        elif node.target is torch.ops.aten.permute.default:
            order = node.args[1]
            assert isinstance(order, (list, tuple))
            dim = order[axis]
            assert isinstance(dim, int)
            axes = [dim % value.ndim]
        elif node.target in (_new_var, torch.ops.aten.alias.default):
            axes = [axis]
        else:
            # An inserted or removed unit dimension and a coordinate-preserving
            # reshape keep both the extent and its element stride.
            axes = [
                dim
                for dim in range(value.ndim)
                if env.known_equal(value.shape[dim], result.shape[axis])
                and env.known_equal(value.stride(dim), result.stride(axis))
            ]
        return [(source, axes[0] if axes[0] >= 0 else None)] if len(axes) == 1 else None
    tags = getattr(node.target, "tags", ())
    if torch.Tag.nondeterministic_seeded in tags:
        return None
    if isinstance(lowering, PointwiseLowering):
        operands = lowering.input_nodes(node)
    elif isinstance(lowering, AtenLowering) and torch.Tag.pointwise in tags:
        operands = list(node.all_input_nodes)
    else:
        return None
    args: list[tuple[torch.fx.Node, int | None]] = []
    for source in operands:
        value = source.meta.get("val")
        if not isinstance(value, torch.Tensor):
            args.append((source, None))
            continue
        dim = axis - result.ndim + value.ndim
        if (
            dim < 0
            or env.known_equal(value.shape[dim], 1)
            or env.known_equal(value.stride(dim), 0)
        ):
            args.append((source, None))
        elif env.known_equal(value.shape[dim], result.shape[axis]):
            args.append((source, dim))
        else:
            return None
    return args


def _load_columns(
    node: torch.fx.Node, axis: int, columns: int
) -> list[tuple[int, int, torch.fx.Node | None, int | None]] | None:
    """(subscript position, tensor dim, index value, index axis) of the column."""
    source, indices = node.args[:2]
    if not isinstance(source, torch.fx.Node) or not isinstance(indices, (tuple, list)):
        return None
    tensor = source.meta.get("val")
    if not isinstance(tensor, torch.Tensor):
        return None
    env = CompileEnvironment.current()
    proxy = [i.meta.get("val") if isinstance(i, torch.fx.Node) else i for i in indices]
    group = env.tensor_indexer_broadcast_group(proxy)
    sources: list[tuple[int, int, torch.fx.Node | None, int | None]] = []
    output_dim = tensor_dim = 0
    for pos, (slot, value) in enumerate(zip(indices, proxy, strict=True)):
        if value is None:
            output_dim += 1
            continue
        if isinstance(value, torch.Tensor):
            if group is not None:
                if pos == group[0]:
                    axes = env.tensor_indexer_broadcast_sources(group[1])
                    if 0 <= axis - output_dim < len(axes):
                        for idx, dim in axes[axis - output_dim]:
                            other = indices[pos + idx]
                            if not isinstance(other, torch.fx.Node):
                                return None
                            sources.append((pos + idx, tensor_dim + idx, other, dim))
                    output_dim += len(axes)
            else:
                mapped = env.tensor_indexer_dim_sources(value)
                if 0 <= axis - output_dim < len(mapped):
                    dim = mapped[axis - output_dim]
                    if dim is None or not isinstance(slot, torch.fx.Node):
                        return None
                    sources.append((pos, tensor_dim, slot, dim))
                output_dim += len(mapped)
        elif isinstance(value, slice) and value == slice(None):
            if output_dim == axis:
                if not env.known_equal(tensor.shape[tensor_dim], columns):
                    return None
                sources.append((pos, tensor_dim, None, None))
            output_dim += 1
        elif isinstance(value, torch.SymInt):
            if is_block_size_index(value):
                if output_dim == axis:
                    return None
                output_dim += 1
        elif not isinstance(value, int):
            return None
        tensor_dim += 1
    return sources or None


def _mask_input_axis(
    node: torch.fx.Node, axis: int
) -> tuple[torch.fx.Node, int | None] | None:
    mask = node.args[2]
    if not isinstance(mask, torch.fx.Node):
        return None
    value = mask.meta.get("val")
    env = CompileEnvironment.current()
    dim = (
        axis - node.meta["val"].ndim + value.ndim
        if isinstance(value, torch.Tensor)
        else -1
    )
    if (
        not isinstance(value, torch.Tensor)
        or dim < 0
        or env.known_equal(value.shape[dim], 1)
        or env.known_equal(value.stride(dim), 0)
    ):
        return mask, None
    return mask, dim


def _column_inputs(
    node: torch.fx.Node, axis: int, columns: int
) -> list[tuple[torch.fx.Node, int | None]] | None:
    if node.target is not load:
        return _inputs(node, axis)
    slots = _load_columns(node, axis, columns)
    if slots is None:
        return None
    result = [(source, dim) for _, _, source, dim in slots if source is not None]
    if (mask := _mask_input_axis(node, axis)) is not None:
        result.append(mask)
    return result


def serial_table_destination(subscript: object) -> bool:
    """The serial table copy covers two full table axes and a trailing index."""
    return (
        isinstance(subscript, (tuple, list))
        and len(subscript) >= 3
        and all(
            isinstance(slot, slice) and slot == slice(None) for slot in subscript[:2]
        )
    )


def prepare_column_mask(member: torch.fx.Node, *, protected: bool) -> None:
    if (
        member.target is not load
        or not isinstance(stack := member.args[0], tuple)
        or len(stack) != 2
    ):
        return
    ptr = stack[1]
    if not isinstance(ptr, torch.fx.Node) or ptr.target is not load:
        return
    ptr_value = ptr.meta.get("val")
    if not isinstance(ptr_value, torch.Tensor) or ptr_value.ndim != 2:
        return
    ptr_indices = ptr.args[1]
    if not isinstance(ptr_indices, (tuple, list)) or tuple(ptr_indices) != (
        slice(None),
        slice(None),
    ):
        return
    axis = column_axis(member)
    indices = member.args[1]
    if (
        axis is None
        or not isinstance(indices, (tuple, list))
        or not (
            protected
            or any(
                isinstance(i, torch.fx.Node)
                and isinstance(v := i.meta.get("val"), torch.Tensor)
                and v.ndim == 0
                for i in indices
            )
        )
    ):
        return
    table = ptr.args[0]
    if not isinstance(table, torch.fx.Node) or not isinstance(
        table_value := table.meta.get("val"), torch.Tensor
    ):
        return
    columns = table_value.shape[1]
    if (
        not isinstance(columns, int)
        or columns <= 1
        or not any(
            u.target is store
            and u.args[2] is member
            and serial_table_destination(u.args[1])
            for u in member.users
        )
    ):
        return
    marked: set[tuple[torch.fx.Node, int]] = set()
    memo: dict[tuple[torch.fx.Node, int], bool | None] = {}

    def varies(node: torch.fx.Node, dim: int) -> bool | None:
        key = node, dim
        if key in memo:
            return memo[key]
        value = node.meta.get("val")
        env = CompileEnvironment.current()
        if (
            not isinstance(value, torch.Tensor)
            or env.known_equal(value.shape[dim], 1)
            or env.known_equal(value.stride(dim), 0)
        ) or node.target in (
            full,
            torch.ops.aten.full.default,
            torch.ops.aten.zeros.default,
            torch.ops.aten.ones.default,
        ):
            answer = False
        elif node.target is torch.ops.prims.iota.default:
            answer = (
                dim == 0
                and isinstance(value, torch.Tensor)
                and env.known_equal(value.shape[0], columns)
            )
        elif (sources := _column_inputs(node, dim, columns)) is not None:
            children = [
                varies(arg, index) for arg, index in sources if index is not None
            ]
            answer = None if None in children else node.target is load or any(children)
        else:
            answer = None
        if answer:
            marked.add(key)
        memo[key] = answer
        return answer

    mask = member.args[2]
    assert isinstance(mask, torch.fx.Node)
    varying = varies(mask, axis)
    if varying is False:
        member.meta[_INVARIANT] = True
    elif varying:
        member.meta[_MEMBER_COLUMN] = (columns, axis)
        for producer, dim in marked:
            specs = producer.meta.setdefault(CUTE_MASK_COLUMN_VALUES, [])
            if (columns, dim) not in specs:
                specs.append((columns, dim))


def _storage(node: torch.fx.Node) -> str:
    dtype = node.meta["val"].dtype
    if dtype is torch.bool:
        return "cutlass.Uint8"
    if node.target is load:
        # E4M3FN and packed FP4 loads supply the stored byte to their later
        # conversion. Preserve that byte when holding the individual columns.
        return _cute_scalar_storage_dtype(dtype)
    return CompileEnvironment.current().backend.dtype_str(dtype)


def _captured(
    cg: GenerateAST, source: torch.fx.Node, columns: int, dim: int, column: str
) -> ast.AST | None:
    name = cute_codegen_state(cg).table_mask_values.get((source, columns, dim))
    if name is None:
        return None
    value = expr_from_string(f"{name}[{column}]")
    if source.meta["val"].dtype is torch.bool:
        value = expr_from_string("{x} != cutlass.Uint8(0)", x=value)
    return value


def _allocate(
    cg: GenerateAST, node: torch.fx.Node, columns: int, axis: int
) -> tuple[str, str, str]:
    col = cg.device_function.new_var("mask_column", dce=True)
    name = cg.device_function.new_var("table_mask_values", dce=True)
    dtype = _storage(node)
    cg.add_statement(
        statement_from_string(f"{name} = cute.make_rmem_tensor(({columns},), {dtype})")
    )
    cute_codegen_state(cg).table_mask_values[node, columns, axis] = name
    return name, col, dtype


def _column_loop(
    cg: GenerateAST, column: str, columns: int, body: list[ast.AST]
) -> None:
    loop = statement_from_string(f"for {column} in range({columns}):\n    pass")
    assert isinstance(loop, ast.For)
    loop.body = cast("list[ast.stmt]", body)
    cg.add_statement(loop)


def capture_load(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: Sequence[object],
    tensor_name: str,
    index_exprs: Sequence[str],
    mask_expr: str | None,
    load_mask: ast.AST | None,
) -> None:
    # The normal load emitter already resolved the actual source. For a varying
    # gathered coordinate or input predicate use the same bound builder again,
    # now on the logical column's previously captured coordinate.
    from .cute_reshape import codegen_cute_load_mask_rebound
    from .memory_ops import _cute_resolved_load_mask

    node = state.fx_node
    assert node is not None
    cg = state.codegen
    for columns, axis in node.meta.get(CUTE_MASK_COLUMN_VALUES, ()):
        slots = _load_columns(node, axis, columns)
        assert slots is not None
        pair = _mask_input_axis(node, axis)
        required = [
            (source, dim)
            for _, _, source, dim in slots
            if source is not None
            and dim is not None
            and (columns, dim) in source.meta.get(CUTE_MASK_COLUMN_VALUES, ())
        ]
        if (
            pair is not None
            and pair[1] is not None
            and (columns, pair[1]) in pair[0].meta.get(CUTE_MASK_COLUMN_VALUES, ())
        ):
            required.append((pair[0], pair[1]))
        if any(
            (a, columns, i) not in cute_codegen_state(cg).table_mask_values
            for a, i in required
        ):
            continue
        name, col, dtype = _allocate(cg, node, columns, axis)
        body: list[ast.AST] = []
        with cg.set_statements(body):
            old_indices = state.ast_args[1]
            assert isinstance(old_indices, (tuple, list))
            indices = list(old_indices)
            for pos, _, source, dim in slots:
                if source is not None and dim is not None and (source, dim) in required:
                    value = _captured(cg, source, columns, dim, col)
                    assert value is not None
                    indices[pos] = numeric_tensor_index(
                        state, source.meta["val"], value
                    )
            effective = state._replace(
                ast_args=[state.ast_args[0], indices, *state.ast_args[2:]]
            )
            coords = list(index_exprs)
            # An invariant predicate is already in the load's layout. A
            # substituted column sits with its producer until exchanged.
            explicit = load_mask
            if pair is not None and pair[1] is not None:
                captured = _captured(cg, pair[0], columns, pair[1], col)
                if captured is not None:
                    explicit = codegen_cute_load_mask_rebound(
                        effective, tensor, subscript, captured
                    )
            pred = mask_expr
            if required:
                coords = _cute_index_exprs(
                    effective,
                    list(subscript),
                    indices,
                    tensor=tensor,
                    inactive_slice_expr="None",
                    inactive_singleton_slice_expr="0",
                )
                pred = _cute_resolved_load_mask(
                    effective,
                    tensor,
                    subscript,
                    coords,
                    explicit,
                )
            for _, dim, source, _ in slots:
                if source is None:
                    coords[dim] = col
            value = (
                f"{dtype}({_cute_scalar_load_expr(tensor_name, coords, tensor.dtype)})"
            )
            if pred:
                value = f"{value} if {pred} else {dtype}(0)"
            cg.add_statement(statement_from_string(f"{name}[{col}] = {value}"))
        _column_loop(cg, col, columns, body)


def capture_pointwise(interp: GraphInterpreter, node: torch.fx.Node) -> None:
    cg = cast("GenerateAST", interp.cg)
    state = cute_codegen_state(cg)
    for columns, axis in node.meta[CUTE_MASK_COLUMN_VALUES]:
        if node.target is torch.ops.prims.iota.default:
            from .aten_lowering import _wrap_iota_coord_expr

            name, col, dtype = _allocate(cg, node, columns, axis)
            value = _wrap_iota_coord_expr(
                interp,
                col,
                node.kwargs.get("start", 0),
                node.kwargs.get("step", 1),
                node.meta["val"].dtype,
                columns,
            )
            _column_loop(
                cg,
                col,
                columns,
                [
                    statement_from_string(
                        f"{name}[{col}] = {dtype}({{value}})", value=value
                    )
                ],
            )
            continue
        sources = _inputs(node, axis)
        if sources is None:
            continue
        keys = [
            (arg, columns, dim)
            for arg, dim in sources
            if dim is not None
            and (columns, dim) in arg.meta.get(CUTE_MASK_COLUMN_VALUES, ())
        ]
        if any(key not in state.table_mask_values for key in keys):
            continue
        inputs = {key[0]: state.table_mask_values[key] for key in keys}
        if not inputs:
            continue
        if node.target in _VIEWS:
            state.table_mask_values[node, columns, axis] = next(iter(inputs.values()))
            continue
        lowering = node.meta["lowering"]
        assert isinstance(lowering, (PointwiseLowering, AtenLowering))
        ctx = copy.copy(interp)
        ctx.env = interp.env.copy()
        panel, col, dtype = _allocate(cg, node, columns, axis)
        body: list[ast.AST] = []
        with cg.set_statements(body):
            for arg, name in inputs.items():
                value = expr_from_string(f"{name}[{col}]")
                if arg.meta["val"].dtype is torch.bool:
                    value = expr_from_string("{x} != cutlass.Uint8(0)", x=value)
                cast("dict[torch.fx.Node, object]", ctx.env)[arg] = value
            # The ordinary interpreter has already exchanged its scalar inputs.
            # Replacing a varying operand with its held column restores its
            # producer layout. Exchange just those replacements into the
            # consumer layout; invariant operands already occupy that layout.
            from ..rebound_dims import REBOUND_CHECK_TARGETS
            from .cute_reshape import check_pointwise_rebound_block_ids

            if (
                isinstance(lowering, PointwiseLowering)
                or node.target in REBOUND_CHECK_TARGETS
            ):
                exchanged = check_pointwise_rebound_block_ids(
                    cg, node, operand_env=ctx.env, only_operands=inputs.keys()
                )
                cast("dict[torch.fx.Node, object]", ctx.env).update(exchanged)
            result = lowering.codegen(ctx, node)
            assert isinstance(result, ast.AST)
            interp.cg.add_statement(
                statement_from_string(
                    f"{panel}[{col}] = {dtype}({{value}})", value=result
                )
            )
        _column_loop(cg, col, columns, body)


def member_columns(state: CodegenState, member: torch.fx.Node) -> str | None:
    info = member.meta.get(_MEMBER_COLUMN)
    if info is None:
        return None
    mask = member.args[2]
    assert isinstance(mask, torch.fx.Node)
    columns, axis = info
    return cute_codegen_state(state.codegen).table_mask_values.get(
        (mask, columns, axis)
    )
