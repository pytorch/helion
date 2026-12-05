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
from ..ast_extension import statement_from_string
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
    idx_str = ", ".join(parts)
    plan = state.fx_node.meta.get(TENSORCORE_PLAN_META) if state.fx_node else None
    from .ordered_carry import emit_carry_store

    if not isinstance(plan, (DmaScatterPlan, OneHotScatterPlan)):
        # The ref takes the block that its index names, which has no axis
        # for a ``None``.  A store through an index tensor keeps the value of
        # its subscript's shape: ``gather.build_scatter_plan`` declines a
        # ``None`` beside the one-hot projection.
        if none_dims:
            pallas_codegen.note_new_axis_write(state, tensor)
        value = pallas_codegen.without_unit_axes(value, none_dims)
    if not isinstance(plan, (DmaScatterPlan, OneHotScatterPlan)) and (
        state.device_function.carry_tiles
    ):
        if emit_carry_store(state, tensor, name, parts, value):
            return
    extra_mask = state.proxy_arg(3)
    if extra_mask is not None and extra_mask is not True:
        # A store writes its whole block.  Leaving the elements that a mask
        # excludes (a tensor's, or all of them where the mask is a bool that
        # is false; None and True are no mask) takes a read of the block it
        # stores into: the buffer of an inner loop does not hold the tensor,
        # and an output that the kernel otherwise only writes is not passed
        # in.  (A carried store has declined its mask by now, in its own
        # words; a store through an index tensor did when it was planned.)
        raise exc.BackendUnsupported(
            "pallas",
            "extra_mask on hl.store; select the stored value instead: "
            "out[index] = torch.where(mask, value, out[index])",
        )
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

    result = _maybe_materialize_tile_index_load(state, tensor, subscript)
    if result is None:
        result = pallas_codegen.load_expr(state, list(subscript), tensor)
    extra_mask = state.proxy_arg(2)
    if extra_mask is None or extra_mask is True:
        return result
    # ``hl.load`` gives 0 where its extra_mask is false: in the elements of
    # a tensor, and everywhere for a mask that is false as a whole.
    mask = pallas_codegen.mask_in_block_dims(
        state.ast_arg(2), extra_mask, tensor, subscript, "hl.load"
    )
    return pallas_codegen.select_by_mask(result, mask, tensor.dtype)


def _codegen_resident_load(state: CodegenState) -> ast.AST:
    tensor = state.proxy_arg(0)
    subscript = state.proxy_arg(1)
    assert isinstance(tensor, torch.Tensor)
    assert isinstance(subscript, (list, tuple))
    return pallas_codegen.resident_ref_load_expr(state, list(subscript), tensor)
