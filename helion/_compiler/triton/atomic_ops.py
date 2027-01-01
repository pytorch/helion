"""Triton-backend codegen for the atomic ops defined in ``helion.language.atomic_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "triton")``
registrations; ``atomic_ops`` imports it at the bottom so registration keeps the
same eager timing as before.
"""

from __future__ import annotations

import ast
import math
from typing import TYPE_CHECKING

import torch
from torch._inductor.utils import triton_type

from ... import exc
from ...language import _decorators
from ...language.atomic_ops import _to_ast_values
from ...language.atomic_ops import atomic_add
from ...language.atomic_ops import atomic_and
from ...language.atomic_ops import atomic_cas
from ...language.atomic_ops import atomic_extra_mask
from ...language.atomic_ops import atomic_max
from ...language.atomic_ops import atomic_min
from ...language.atomic_ops import atomic_or
from ...language.atomic_ops import atomic_sem
from ...language.atomic_ops import atomic_xchg
from ...language.atomic_ops import atomic_xor
from .. import loop_dependency_checker
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..host_function import HostFunction
from ..indexing_strategy import SubscriptIndexing
from ..indexing_strategy import mask_without_leading_ones
from ..indexing_strategy import operand_without_leading_ones
from ..loop_dependency_checker import INTRA_LOOP_RAW_BARRIER_META
from .backend import integer_float_operand
from .tracing_ops import broadcast_singleton_tail

if TYPE_CHECKING:
    from ..inductor_lowering import CodegenState


def _sem(state: CodegenState) -> object:
    return atomic_sem(state.proxy_args)


def _program_sync_supported() -> bool:
    # TileIR does not legalize tl.debug_barrier (ttg.barrier); see generate_ast.
    return CompileEnvironment.current().backend_name != "tileir"


def _sync_before(state: CodegenState, target: torch.Tensor) -> None:
    """The barrier ``mark_intra_loop_raw_barriers`` asks for before an atomic,
    which reads its target (another thread's store to it, earlier in the body
    or in an earlier iteration, may still be pending), else the release
    barrier; the former does what the latter would."""
    if state.fx_node is not None and state.fx_node.meta.get(
        INTRA_LOOP_RAW_BARRIER_META
    ):
        # A release takes the full barrier, which a read barrier is not.
        loop_dependency_checker.emit_intra_loop_raw_barrier(
            state, target, full=_releases(state)
        )
    else:
        _sync_before_release(state)


def _releases(state: CodegenState) -> bool:
    return _sem(state) in ("release", "acq_rel") and _program_sync_supported()


def _sync_before_release(state: CodegenState) -> None:
    # Triton issues a scalar atomic from one thread; bar.sync puts every thread's
    # writes (TMA drained) before that release. Branches are uniform per program.
    if _releases(state):
        for drain in state.device_function.async_store_drain():
            state.add_statement(drain)
        state.add_statement(statement_from_string("tl.debug_barrier()"))


def _sync_after_acquire(state: CodegenState, atomic: ast.AST) -> ast.AST:
    if _sem(state) not in ("acquire", "acq_rel") or not _program_sync_supported():
        return atomic
    fx_node = state.fx_node
    # A used scalar result is broadcast through smem behind a bar.sync (Triton's
    # AtomicRMWOpConversion/AtomicCASOpConversion); else only the issuing threads
    # have acquired.
    broadcast = (
        fx_node is not None and len(fx_node.users) > 0 and fx_node.meta["val"].ndim == 0
    )
    fences = state.device_function.async_load_fence()
    if broadcast and not fences:
        return atomic
    old = state.codegen.lift(atomic, prefix="atomic_old")
    if not broadcast:
        state.add_statement(statement_from_string("tl.debug_barrier()"))
    for fence in fences:
        state.add_statement(fence)
    return old


def _float_operand(
    state: CodegenState, dtype: torch.dtype, pos: int, value: ast.AST
) -> ast.AST:
    # A Python float would go through fp32 on its way to a double.
    # A rounded float expression needs no intermediate integer.
    proxy = state.proxy_arg(pos)
    if dtype == torch.float64 and type(proxy) is float and math.isfinite(proxy):
        return expr_from_string("tl.full([], {x}, tl.float64)", x=value)
    text = state.device_function.float_rounding_expr(proxy, value)
    if text is not None:
        return expr_from_string(text)
    if dtype is torch.bfloat16:
        return integer_float_operand(value, proxy, dtype)
    return value


def _codegen_common(
    op: str, state: CodegenState, value_exprs: list[ast.AST]
) -> ast.AST:
    """Route any single-value atomic op through the atomic_indexing strategy."""
    target = state.proxy_arg(0)
    index = state.proxy_arg(1)
    sem = expr_from_string(repr(_sem(state)))

    assert isinstance(target, torch.Tensor)
    assert isinstance(index, list)

    host_function = HostFunction.current()
    if target not in host_function.tensor_to_origin:
        raise exc.AtomicOnDeviceTensor(op)

    device_fn = state.device_function
    if target.dtype.is_floating_point:
        value_exprs = [_float_operand(state, target.dtype, 2, value_exprs[0])]
    value_exprs[0] = broadcast_singleton_tail(state, 2, value_exprs[0])
    _sync_before(state, target)
    fx_node = state.fx_node
    epilogue_subtile_group_id = (
        None if fx_node is None else fx_node.meta.get("epilogue_subtile_group_id")
    )
    if epilogue_subtile_group_id is None:
        indexing_idx = device_fn.atomic_op_index
        device_fn.atomic_op_index += 1
    elif fx_node is not None and fx_node.meta.get(
        "epilogue_subtile_primary_output", False
    ):
        indexing_idx = device_fn.atomic_op_index
        device_fn.atomic_op_index += 1
        device_fn.epilogue_subtile_atomic_indices[epilogue_subtile_group_id] = (
            indexing_idx
        )
    else:
        indexing_idx = device_fn.epilogue_subtile_atomic_indices[
            epilogue_subtile_group_id
        ]
    strategy = device_fn.get_atomic_indexing_strategy(indexing_idx)
    # (The mask as hl.store takes it: without the dims of one element ahead of
    # the region's.)
    mask = atomic_extra_mask(state.proxy_args)
    extra_mask = state.ast_args[-1] if mask is not None else None
    assert isinstance(extra_mask, (type(None), ast.AST))
    if isinstance(extra_mask, ast.AST):
        extra_mask = broadcast_singleton_tail(state, -1, extra_mask)
    extra_mask = mask_without_leading_ones(state, extra_mask, mask, target, index)
    return _sync_after_acquire(
        state,
        strategy.codegen_atomic(
            op, state, target, index, value_exprs[0], sem, extra_mask
        ),
    )


@_decorators.codegen(atomic_add, "triton")
def _(state: CodegenState) -> ast.AST:
    value_expr = state.ast_args[2]
    return _codegen_common("atomic_add", state, _to_ast_values([value_expr]))


@_decorators.codegen(atomic_xchg, "triton")
def _(state: CodegenState) -> ast.AST:
    value_expr = state.ast_args[2]
    return _codegen_common("atomic_xchg", state, _to_ast_values([value_expr]))


@_decorators.codegen(atomic_and, "triton")
def _(state: CodegenState) -> ast.AST:
    value_expr = state.ast_args[2]
    return _codegen_common("atomic_and", state, _to_ast_values([value_expr]))


@_decorators.codegen(atomic_or, "triton")
def _(state: CodegenState) -> ast.AST:
    value_expr = state.ast_args[2]
    return _codegen_common("atomic_or", state, _to_ast_values([value_expr]))


@_decorators.codegen(atomic_xor, "triton")
def _(state: CodegenState) -> ast.AST:
    value_expr = state.ast_args[2]
    return _codegen_common("atomic_xor", state, _to_ast_values([value_expr]))


@_decorators.codegen(atomic_max, "triton")
def _(state: CodegenState) -> ast.AST:
    value_expr = state.ast_args[2]
    return _codegen_common("atomic_max", state, _to_ast_values([value_expr]))


@_decorators.codegen(atomic_min, "triton")
def _(state: CodegenState) -> ast.AST:
    value_expr = state.ast_args[2]
    return _codegen_common("atomic_min", state, _to_ast_values([value_expr]))


@_decorators.codegen(atomic_cas, "triton")
def _(state: CodegenState) -> ast.AST:
    exp_expr = state.ast_args[2]
    val_expr = state.ast_args[3]
    target = state.proxy_arg(0)
    index = state.proxy_arg(1)
    sem = expr_from_string(repr(_sem(state)))

    assert isinstance(target, torch.Tensor)
    assert isinstance(index, list)

    # CAS always uses pointer (not a TMA reduction op, two values),
    # but increment the counter to keep per-op atomic_indexing aligned.
    device_fn = state.device_function
    device_fn.atomic_op_index += 1
    _sync_before(state, target)

    indices = SubscriptIndexing.create(state, target, index, for_store=True)
    name = state.device_function.tensor_arg(target).name
    output_size = SubscriptIndexing.compute_shape(target, index, state)
    if indices.has_mask():
        # Triton's CAS takes no mask: a masked-off lane instead swaps an
        # element for its own expected value, a no-op.  Each index past its
        # dim wraps around (clamped in case it is past twice), which keeps
        # such lanes in bounds without piling them onto a few addresses.
        fn = state.device_function
        terms = []
        for i, dim_index in enumerate(indices.dim_index_exprs):
            if CompileEnvironment.current().known_equal(target.size(i), 1):
                continue
            size = fn.tensor_size(target, i).name
            stride = fn.tensor_stride(target, i).name
            terms.append(
                f"tl.minimum(tl.where({dim_index} < {size}, {dim_index},"
                f" {dim_index} - {size}), {size} - 1) * {stride}"
            )
        if terms:
            indices = indices._replace(index_expr=expr_from_string(" + ".join(terms)))
    offset = indices.broadcast_offset(state, output_size)
    if (
        output_size
        and not indices.block_shaped_offset
        and not indices.needs_broadcast()
    ):
        # Every block-indexed dim has one element (``out[row, :]`` on an
        # [N, 1] tensor), so no term of the offset has the region's dims and
        # the pointer is a scalar.  The operands are broadcast to those dims
        # below, and Triton's CAS wants the pointer's shape of them: a block
        # shaped zero gives it the dims, as for a masked load.
        env = CompileEnvironment.current()
        zeros = env.backend.zeros_expr(
            state.tile_strategy.shape_str(output_size), env.index_type()
        )
        offset = expr_from_string(f"{{offset}} + {zeros}", offset=offset)

    exp_ast, val_ast = _to_ast_values([exp_expr, val_expr])
    if target.dtype.is_floating_point:
        exp_ast = _float_operand(state, target.dtype, 2, exp_ast)
        val_ast = _float_operand(state, target.dtype, 3, val_ast)
    # Triton's CAS neither broadcasts nor converts cmp and val to the
    # pointer's block and element type (a value computed in float32 for a
    # float16 target is not converted either), so make them match.
    dtype = triton_type(target.dtype)
    shape = state.tile_strategy.shape_str(output_size)

    def as_operand(proxy: object, value: ast.AST) -> ast.AST:
        if not output_size:
            # A literal Triton already types like the target needs no cast
            if (
                isinstance(proxy, int)
                and not isinstance(proxy, bool)
                and target.dtype == torch.int32
                and -(2**31) <= proxy < 2**31
            ) or (isinstance(proxy, float) and target.dtype == torch.float32):
                return value
            return expr_from_string(f"tl.cast({{value}}, {dtype})", value=value)
        if isinstance(proxy, torch.Tensor):
            # ``tl.broadcast_to`` refuses another rank than its shape's: the
            # operand gets one dim for each dim of the POINTER, whatever its
            # own rank and wherever it has one element.
            value = operand_without_leading_ones(
                state,
                value,
                tuple(proxy.shape),
                output_size,
                index=index,
                every_dim=True,
            )
        return expr_from_string(
            f"tl.broadcast_to(tl.cast({{value}}, {dtype}), {shape})", value=value
        )

    exp_ast = broadcast_singleton_tail(state, 2, exp_ast)
    val_ast = broadcast_singleton_tail(state, 3, val_ast)
    exp_ast = as_operand(state.proxy_arg(2), exp_ast)
    val_ast = as_operand(state.proxy_arg(3), val_ast)
    if indices.has_mask():
        mask = state.codegen.lift(indices.mask_expr, dce=True, prefix="cas_mask").id
        exp = state.codegen.lift(exp_ast, dce=True, prefix="cas_exp").id
        exp_ast = expr_from_string(exp)
        val_ast = expr_from_string(f"tl.where({mask}, {{val}}, {exp})", val=val_ast)
    atomic = expr_from_string(
        f"tl.atomic_cas({name} + {{offset}}, {{exp}}, {{val}}, sem={{sem}})",
        offset=offset,
        exp=exp_ast,
        val=val_ast,
        sem=sem,
    )
    return _sync_after_acquire(state, atomic)
