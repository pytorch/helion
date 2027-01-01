"""Pallas-backend codegen for ops defined in ``helion.language.memory_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "pallas")``
registrations; ``memory_ops`` imports it at the bottom so registration keeps
the same eager timing as before.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ...language import _decorators
from ...language.memory_ops import _maybe_materialize_tile_index_load
from ...language.memory_ops import load
from ...language.memory_ops import store
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from . import codegen as pallas_codegen

if TYPE_CHECKING:
    import ast

    from ..inductor_lowering import CodegenState


@_decorators.codegen(store, "pallas")
def _(state: CodegenState) -> None:
    from ... import exc
    from .dma import emit_immediate_indirect_transfer
    from .integer_operands import memory_value
    from .tensorcore_plan import TENSORCORE_PLAN_META
    from .tensorcore_plan import DmaScatterPlan
    from .tensorcore_plan import OneHotScatterPlan

    tensor = state.proxy_arg(0)
    subscript = state.proxy_arg(1)
    assert isinstance(subscript, (list, tuple))
    value = memory_value(state, 2, state.ast_arg(2))
    assert isinstance(tensor, torch.Tensor)
    pallas_codegen.decline_paired_tile_index_store(
        state, subscript, tensor, state.proxy_arg(2)
    )
    # A float for an integer tensor, and a number for a 16-bit float tensor,
    # is converted where eager's store is known to take it, and refused
    # otherwise.
    if pallas_codegen.float_number_is_converted(
        tensor,
        state.proxy_arg(2),
        stored_as_float=True,
        use="the value stored into",
        assigned=True,
    ):
        value = pallas_codegen.scalar_in_tensor_dtype(tensor, value, state.proxy_arg(2))
    value = pallas_codegen.broadcast_value_for_store(
        state, tensor, subscript, value, state.proxy_arg(2)
    )
    arg_name = state.device_function.tensor_arg(tensor).name
    name = state.device_function.pallas_tensor_ref_name(tensor)
    name = pallas_codegen.vmem_name(state, name)
    # Increment memory op index to stay in sync with triton backend
    device_fn = state.device_function
    device_fn.device_store_index += 1
    device_fn.device_memory_op_index += 1
    parts, none_dims = pallas_codegen.index_parts(state, subscript, tensor)
    checks: list[str] = []
    if state.fx_node is not None and state.fx_node.args[3] is True:
        # A true mask selects every lane, but a scalar tensor coordinate
        # outside [0, size) still masks the entire access, as for a load.
        checks = pallas_codegen.prepare_scalar_access(
            state, tensor, name, parts, list(subscript), masked=True
        )
        idx_str = ", ".join(parts)
    else:
        idx_str = pallas_codegen.write_index_str(parts, subscript, tensor, name)
    plan = state.fx_node.meta.get(TENSORCORE_PLAN_META) if state.fx_node else None
    from .ordered_carry import emit_carry_store

    if not isinstance(plan, DmaScatterPlan):
        # Both the ref and the one-hot projection take the block without
        # the unit axes inserted by None.
        if none_dims:
            pallas_codegen.note_new_axis_write(state, tensor)
        value = pallas_codegen.without_unit_axes(value, none_dims)
    if not isinstance(plan, (DmaScatterPlan, OneHotScatterPlan)) and (
        state.device_function.carry_tiles
    ):
        if emit_carry_store(state, tensor, name, parts, value):
            return
    if (
        state.fx_node is not None
        and state.fx_node.args[3] is not None
        and state.fx_node.args[3] is not True
    ):
        raise exc.BackendUnsupported("pallas", "extra_mask on stores is not supported")
    # Symbolic clamps must use the logical rows of the int16 view, even
    # when the launcher packs pairs of FP16 rows in an int32 ref.
    name = pallas_codegen.projection_ref(state, tensor, name)
    value = pallas_codegen.sliced_value_for_store(
        state,
        tensor,
        subscript,
        parts,
        value,
        ref_name=None if isinstance(plan, DmaScatterPlan) else name,
    )
    if isinstance(plan, DmaScatterPlan):
        dma_ref = pallas_codegen.memory_op_dma_scratch(state)
        if dma_ref is None:
            raise exc.InvalidConfig(
                "indirect DMA store was not admitted by the active scheduler"
            )
        state.codegen.add_statement(
            statement_from_string(f"{dma_ref}[...] = {{value}}", value=value)
        )
        # The fori scheduler emits the writeback after the body. Root grids
        # have no enclosing scheduler, so this call emits it immediately.
        emit_immediate_indirect_transfer(state, plan, arg_name)
        return
    from .gather import emit_scatter_store

    if isinstance(plan, OneHotScatterPlan):
        value = emit_scatter_store(state, plan.plan, name, idx_str, value)
    value = pallas_codegen.merge_partial_store(
        state, tensor, subscript, parts, name, idx_str, value
    )
    write = pallas_codegen.store_statement(state, tensor, name, idx_str, value)
    if checks:
        from .tracing_ops import _pl_when

        write = _pl_when(state, " & ".join(checks), "store_if_in_bounds", [write])
    state.codegen.add_statement(write)


def _apply_extra_mask(
    state: CodegenState, tensor: torch.Tensor, expr: ast.AST
) -> ast.AST:
    assert state.fx_node is not None
    if state.fx_node.args[2] is not None:
        dtype_str = CompileEnvironment.current().backend.dtype_str(tensor.dtype)
        subscript = state.proxy_arg(1)
        assert isinstance(subscript, (list, tuple))
        return expr_from_string(
            f"jnp.where({{mask}}, {{val}}, jnp.asarray(0, dtype={dtype_str}))",
            # Dims of one ahead of the block's are dropped, as reference mode
            # drops them; a mask known not to fit the block is declined.
            mask=pallas_codegen.mask_in_block_dims(
                state.ast_arg(2), state.proxy_arg(2), tensor, subscript, "hl.load"
            ),
            val=expr,
        )
    return expr


@_decorators.codegen(load, "pallas")
def _(state: CodegenState) -> ast.AST:
    from .view_ops import _resident_plan

    assert state.fx_node is not None
    if _resident_plan(state.fx_node) is not None:
        return _codegen_resident_load(state)

    tensor = state.proxy_arg(0)
    subscript = state.proxy_arg(1)
    assert isinstance(tensor, torch.Tensor)
    assert isinstance(subscript, (list, tuple))

    tile_index_result = _maybe_materialize_tile_index_load(state, tensor, subscript)
    if tile_index_result is not None:
        return _apply_extra_mask(state, tensor, tile_index_result)

    return _apply_extra_mask(
        state, tensor, pallas_codegen.load_expr(state, list(subscript), tensor)
    )


def _codegen_resident_load(state: CodegenState) -> ast.AST:
    tensor = state.proxy_arg(0)
    subscript = state.proxy_arg(1)
    assert isinstance(tensor, torch.Tensor)
    assert isinstance(subscript, (list, tuple))
    return pallas_codegen.resident_ref_load_expr(state, list(subscript), tensor)
