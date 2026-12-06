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
    from .tensorcore_plan import TENSORCORE_PLAN_META
    from .tensorcore_plan import DmaScatterPlan
    from .tensorcore_plan import OneHotScatterPlan

    tensor = state.proxy_arg(0)
    subscript = state.proxy_arg(1)
    assert isinstance(subscript, (list, tuple))
    value = state.ast_arg(2)
    assert isinstance(tensor, torch.Tensor)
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
    parts, _ = pallas_codegen.index_parts(state, subscript, tensor)
    idx_str = ", ".join(parts)
    plan = state.fx_node.meta.get(TENSORCORE_PLAN_META) if state.fx_node else None
    from .ordered_carry import emit_carry_store

    if not isinstance(plan, (DmaScatterPlan, OneHotScatterPlan)) and (
        state.device_function.carry_tiles
    ):
        if emit_carry_store(state, tensor, name, parts, value):
            return
    if state.fx_node is not None and state.fx_node.args[3] is not None:
        raise exc.BackendUnsupported("pallas", "extra_mask on stores is not supported")
    value = pallas_codegen.sliced_value_for_store(
        state,
        tensor,
        subscript,
        parts,
        value,
        ref_name=(
            None if isinstance(plan, (DmaScatterPlan, OneHotScatterPlan)) else name
        ),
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
    state.codegen.add_statement(
        statement_from_string(f"{name}[{idx_str}] = {{value}}", value=value)
    )


def _apply_extra_mask(
    state: CodegenState, tensor: torch.Tensor, expr: ast.AST
) -> ast.AST:
    assert state.fx_node is not None
    if state.fx_node.args[2] is not None:
        dtype_str = CompileEnvironment.current().backend.dtype_str(tensor.dtype)
        return expr_from_string(
            f"jnp.where({{mask}}, {{val}}, jnp.asarray(0, dtype={dtype_str}))",
            mask=state.ast_arg(2),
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
