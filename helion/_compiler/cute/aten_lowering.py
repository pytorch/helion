"""CuTe-backend ``register_codegen`` handlers for the aten lowerings whose
lowering objects live in ``helion/_compiler/aten_lowering.py``.

Backend-specific codegen bodies live here (not in the backend-neutral
``aten_lowering`` module).  Importing this module runs the
``@<op>_lowering.register_codegen("cute")`` registrations; ``aten_lowering``
imports it at the bottom so registration keeps the same eager timing as before.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch
from torch._inductor.codegen.simd import constant_repr
from torch.fx.node import Node
from torch.fx.node import map_arg

from ... import exc
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..aten_lowering import Lowering
from ..aten_lowering import LoweringContext
from ..aten_lowering import _argreduce_schema
from ..aten_lowering import _env_arg
from ..aten_lowering import addmm_lowering
from ..aten_lowering import arange_default_lowering
from ..aten_lowering import argmax_lowering
from ..aten_lowering import argmin_lowering
from ..aten_lowering import baddbmm_lowering
from ..aten_lowering import bmm_lowering
from ..aten_lowering import codegen_full
from ..aten_lowering import codegen_scalar_tensor
from ..aten_lowering import expand_lowering
from ..aten_lowering import full_lowering
from ..aten_lowering import gather_lowering
from ..aten_lowering import iota_lowering
from ..aten_lowering import mm_lowering
from ..aten_lowering import permute_lowering
from ..aten_lowering import reshape_lowering
from ..aten_lowering import rolled_reduction_iota_index
from ..aten_lowering import scalar_tensor_lowering
from ..aten_lowering import sort_lowering
from ..aten_lowering import squeeze_lowering
from ..aten_lowering import stack_lowering
from ..aten_lowering import topk_lowering
from ..aten_lowering import unsqueeze_lowering
from ..aten_lowering import view_dtype_lowering
from ..aten_lowering import view_lowering
from ..aten_lowering import where_lowering
from ..compile_environment import CompileEnvironment
from ..compile_environment import _to_sympy
from ..dtype_utils import WIDE_INTEGERS
from ..dtype_utils import cast_ast
from .argreduce import codegen_cute_tile_argreduce
from .cute_mma import codegen_cute_mma
from .cute_mma import codegen_cute_mma_direct_mm
from .dtypes import cute_cast_text
from .dtypes import cute_unsigned_read
from .indexing import CutePackedAffineLoad
from .indexing import CutePackedTerms
from .indexing import CuteShapeChainView
from .indexing import CuteSortableLoad
from .indexing import is_cute_shape_chain_target
from .indexing import match_cute_affine_range_iota
from .iota_utils import cute_free_arange_indexed_dim_key
from .iota_utils import cute_free_arange_lanes
from .iota_utils import cute_free_arange_memory_index_positions
from .iota_utils import cute_iota_has_atomic_tensor_index_only_users
from .iota_utils import cute_padded_range_reduction_block
from .iota_utils import cute_range_reaches_rolled_reduction
from .iota_utils import cute_range_tile
from .iota_utils import range_passes_int32
from .math_templates import bool_extremum_expr
from .matmul_fallback import _emit_cute_matmul
from .matmul_fallback import _emit_cute_matmul_n_collapse
from .matmul_utils import cute_lower_rhs_for_matmul
from .matmul_utils import cute_outer_accumulates_result
from .matmul_utils import cute_outer_accumulator_dtype
from .matmul_utils import cute_outer_accumulator_out_dtype
from .matmul_utils import cute_rematerialize_rhs_at_contraction_block
from .matmul_utils import cute_rematerialize_rhs_at_index_override
from .matmul_utils import cute_resolve_active_block_id
from .matmul_utils import cute_resolve_active_matmul_k_block_id
from .matmul_utils import cute_static_k_invariant_extent
from .matmul_utils import cute_static_mn_collapse_n_block_id
from .matmul_utils import cute_static_serial_matmul_k_extent
from .matmul_utils import cute_synthetic_lane_k_extent
from .matmul_utils import emit_cute_serial_mm_from_load_views
from .matmul_utils import emit_cute_serial_scalar_mm_from_loads
from .matmul_utils import emit_cute_synthetic_lane_fold_mm
from .memory_ops import _cute_constant_along_needs
from .memory_ops import bool_byte_source
from .memory_ops import is_raw_e4m3fn_load_value
from .memory_ops import preserve_bool_byte
from .state import cute_codegen_state
from .synthetic_axes import allocate_arange_coord
from .tcgen05_constants import TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY
from .uniform_comparison import match_uniform_magnitude

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..generate_ast import GenerateAST

_SYNTHETIC_LANE_FOLD_UNSUPPORTED = (
    "CuTe synthetic-lane K matmul fold only supports scaled or permuted "
    "direct-load operands"
)


def _requested_tcgen05_flat_role_coordinates(ctx: LoweringContext) -> bool:
    return bool(
        ctx.cg.device_function.config.get(
            TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY, False
        )
    )


def _reject_tcgen05_flat_role_coordinates_fallback() -> None:
    raise exc.BackendUnsupported(
        "cute",
        f"{TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY}=True requires "
        "active-K-loop tcgen05 MMA lowering",
    )


def _serial_mm_from_load_views(
    ctx: LoweringContext,
    node: Node,
    out_dtype: torch.dtype | None,
    *,
    acc: ast.AST | None = None,
) -> ast.AST | None:
    """Serial-K matmul over load views; an addmm/baddbmm passes its ``acc``."""
    acc_dtype = None
    if acc is None:
        lhs_node, rhs_node = node.args[:2]
    else:
        acc_node, lhs_node, rhs_node = node.args[:3]
        assert isinstance(acc_node, Node)
        acc_dtype = acc_node.meta["val"].dtype
    assert isinstance(lhs_node, Node)
    assert isinstance(rhs_node, Node)
    result = emit_cute_serial_mm_from_load_views(
        ctx.cg,
        ctx.env,
        node,
        lhs_node,
        rhs_node,
        acc=acc,
        acc_dtype=acc_dtype,
        out_dtype=out_dtype,
    )
    if result is not None:
        if _requested_tcgen05_flat_role_coordinates(ctx):
            _reject_tcgen05_flat_role_coordinates_fallback()
    return result


def _converted_fill_cute(ctx: LoweringContext, node: Node, value: object) -> object:
    """One element per thread: the fill's ``value`` converted as the
    pointwise lowering converts it, where that is not the DSL's own
    conversion: an integer or a bool to the float dtype
    (``integer_to_float_expr``), where MLIR could fold an 8-bit float
    conversion into it, and a constant of the config or a literal to a
    16-bit float or to fp32, which the fill holds as a tensor of its dtype
    does (``converted_scalar``, ``fill_literal_in_dtype``); None for any
    other fill."""
    from .handler_ops import converted_scalar
    from .handler_ops import fill_literal_in_dtype
    from .handler_ops import keeps_the_dsls_doubles
    from .handler_ops import scalar_value_dtype

    dtype = node.kwargs.get("dtype", torch.get_default_dtype())
    if not isinstance(dtype, torch.dtype):
        return None
    if not isinstance(value, Node):
        if keeps_the_dsls_doubles(node, ctx.cg.device_function):
            # A fill of an expression with a reciprocal root of a number in
            # a power keeps its double.
            return None
        return fill_literal_in_dtype(value, dtype)
    value_ast = _env_arg(ctx, value)
    if not isinstance(value_ast, ast.AST):
        return None
    return converted_scalar(
        value_ast,
        dtype,
        scalar_value_dtype(value.meta.get("val")),
        ctx.cg.device_function,
        fill=True,
        node=node,
    )


@full_lowering.register_codegen("cute")
def codegen_full_cute(ctx: LoweringContext, node: Node) -> object:
    converted = _converted_fill_cute(ctx, node, node.args[1])
    return codegen_full(ctx, node) if converted is None else converted


@scalar_tensor_lowering.register_codegen("cute")
def codegen_scalar_tensor_cute(ctx: LoweringContext, node: Node) -> object:
    converted = _converted_fill_cute(ctx, node, node.args[0])
    return codegen_scalar_tensor(ctx, node) if converted is None else converted


@where_lowering.register_codegen("cute")
def codegen_where_cute(ctx: LoweringContext, node: Node) -> object:
    env = CompileEnvironment.current()
    cond, x, y = map_arg(node.args, lambda arg: _env_arg(ctx, arg))

    def ensure_ast(value: object) -> ast.AST:
        if isinstance(value, ast.AST):
            return value
        if isinstance(value, (int, float, bool)):
            return expr_from_string(constant_repr(value))
        raise AssertionError(f"unsupported where operand: {type(value)!r}")

    output = node.meta.get("val")
    x_ast = ensure_ast(x)
    y_ast = ensure_ast(y)
    if match_uniform_magnitude(node) is not None:
        # ``y`` fits int32: flip its bits where the sign bit is set, two int32
        # instructions for a comparison, two subtractions and a select of int64.
        return expr_from_string(
            "cutlass.Int64(cutlass.Int32({y}) ^ (cutlass.Int32({y}) >> 31))", y=y_ast
        )
    if isinstance(output, torch.Tensor):
        from .handler_ops import integer_to_float_expr
        from .handler_ops import unsigned_word_numeric_type

        def arm(expr: ast.AST, source: object) -> ast.AST:
            val = source.meta.get("val") if isinstance(source, Node) else None
            carrier = (
                unsigned_word_numeric_type(val.dtype, ctx.cg.device_function)
                if isinstance(val, torch.Tensor) and val.dtype != output.dtype
                else None
            )
            if carrier is not None:
                expr = expr_from_string(f"{carrier}({{value}})", value=expr)
            if is_raw_e4m3fn_load_value(source, ctx.cg.device_function):
                return expr_from_string(
                    "({value}).bitcast(cutlass.Float8E4M3FN)", value=expr
                )
            if (
                isinstance(val, torch.Tensor)
                and val.dtype in WIDE_INTEGERS
                and output.dtype in (torch.bfloat16, torch.float32, torch.float64)
            ):
                converted = integer_to_float_expr(
                    expr, output.dtype, val.dtype, ctx.cg.device_function, node
                )
                if converted is not None:
                    return converted
            return env.backend.cast_ast(expr, output.dtype)

        x_ast = arm(x_ast, node.args[1])
        y_ast = arm(y_ast, node.args[2])
    return expr_from_string(
        env.backend.where_expr("{cond}", "{x}", "{y}"),
        cond=ensure_ast(cond),
        x=x_ast,
        y=y_ast,
    )


@unsqueeze_lowering.register_codegen("cute")
def codegen_unsqueeze_cute(ctx: LoweringContext, node: Node) -> object:
    from .cute_reshape import resolve_cute_shape_chain_value

    # One scalar per thread — adding a unit dimension cannot change the value.
    assert not node.kwargs, "unsqueeze kwargs not supported"
    tensor = _env_arg(ctx, cast("Node", node.args[0]))
    if isinstance(tensor, CuteShapeChainView):
        if _shape_chain_only_users(node):
            return CuteShapeChainView(node)
        materialized = resolve_cute_shape_chain_value(ctx, tensor.node)
        if materialized is None:
            raise exc.BackendUnsupported(
                "cute", "virtual shape-chain direct consumers are not yet supported"
            )
        return materialized
    assert isinstance(tensor, ast.AST)
    return tensor


def _shape_chain_only_users(node: Node) -> bool:
    return bool(node.users) and all(
        user.op == "call_function" and is_cute_shape_chain_target(user.target)
        for user in node.users
    )


def _cute_argreduce(ctx: LoweringContext, node: Node, reduction_type: str) -> ast.AST:
    _, dim, keepdim = _argreduce_schema(node)
    return codegen_cute_tile_argreduce(
        ctx,
        node,
        reduction_type,
        dim=dim,
        keepdim=keepdim,
    )


@argmax_lowering.register_codegen("cute")
def codegen_argmax_cute(ctx: LoweringContext, node: Node) -> ast.AST:
    return _cute_argreduce(ctx, node, "argmax")


@argmin_lowering.register_codegen("cute")
def codegen_argmin_cute(ctx: LoweringContext, node: Node) -> ast.AST:
    return _cute_argreduce(ctx, node, "argmin")


@squeeze_lowering.register_codegen("cute")
def codegen_squeeze_cute(ctx: LoweringContext, node: Node) -> object:
    from .cute_reshape import resolve_cute_shape_chain_value

    # Squeeze removes a dimension of size 1 — no data movement needed
    # since each thread still holds the same element.
    tensor = map_arg(node.args[0], lambda arg: _env_arg(ctx, arg))
    if isinstance(tensor, CuteShapeChainView):
        if _shape_chain_only_users(node):
            return CuteShapeChainView(node)
        materialized = resolve_cute_shape_chain_value(ctx, tensor.node)
        if materialized is None:
            raise exc.BackendUnsupported(
                "cute", "virtual shape-chain direct consumers are not yet supported"
            )
        return materialized
    assert isinstance(tensor, ast.AST)
    return tensor


@view_lowering.register_codegen("cute")
@reshape_lowering.register_codegen("cute")
def codegen_view_cute(ctx: LoweringContext, node: Node) -> object:
    from .cute_reshape import codegen_cute_reshape

    return codegen_cute_reshape(ctx, node)


@view_dtype_lowering.register_codegen("cute")
def codegen_view_dtype_cute(ctx: LoweringContext, node: Node) -> object:
    """Reinterpret equal-width numeric values within their owning thread."""
    tensor = map_arg(node.args[0], lambda arg: _env_arg(ctx, arg))
    assert isinstance(tensor, ast.AST)
    target_dtype = node.args[1]
    assert isinstance(target_dtype, torch.dtype)

    input_node = node.args[0]
    assert isinstance(input_node, Node)
    input_val = input_node.meta["val"]
    assert isinstance(input_val, torch.Tensor)
    if input_val.dtype.itemsize != target_dtype.itemsize:
        raise exc.BackendUnsupported(
            "cute",
            f"view.dtype with mismatched widths: "
            f"{input_val.dtype} ({input_val.dtype.itemsize} bytes) -> "
            f"{target_dtype} ({target_dtype.itemsize} bytes)",
        )

    env = CompileEnvironment.current()
    src_dtype_str = env.backend.dtype_str(input_val.dtype)
    tgt_dtype_str = env.backend.dtype_str(target_dtype)

    from ..generate_ast import GenerateAST

    cg = ctx.cg
    assert isinstance(cg, GenerateAST)
    if input_val.dtype is not torch.bool:
        # Round widened arithmetic to its declared dtype. E4M3 loads already
        # carry eight bits, as Uint8 for plain loads and Float8E4M3FN for
        # pointer tables. Float8E4M3FN(Uint8(1)) would change 0x01 to 0x38.
        if not (
            input_val.dtype is torch.float8_e4m3fn
            and is_raw_e4m3fn_load_value(input_node, cg.device_function)
        ):
            tensor = expr_from_string(f"{src_dtype_str}({{_inp}})", _inp=tensor)
        if target_dtype is not torch.bool:
            return expr_from_string(f"({{_inp}}).bitcast({tgt_dtype_str})", _inp=tensor)
        # A later view(int8) must see 0x80 as -128 even though its predicate is true.
        raw = expr_from_string("({_inp}).bitcast(cutlass.Uint8)", _inp=tensor)
        return preserve_bool_byte(cg, node, raw)

    if target_dtype is torch.bool:
        return tensor
    if (
        source := bool_byte_source(input_node, ctx.env, cg.device_function)
    ) is not None:
        byte = cute_codegen_state(cg).bool_storage_bytes.get(source)
        if byte is None:
            raise exc.BackendUnsupported(
                "cute", "view.dtype without the original bool byte"
            )
        if target_dtype is torch.uint8:
            return expr_from_string(byte)
        return expr_from_string(f"{byte}.bitcast({tgt_dtype_str})")

    # A bool that the kernel computes has no byte to keep: each thread
    # converts its own value.  (Staged in shared memory at the value's
    # coordinates, the threads that a mask of another loop tells apart
    # stored to one slot and read the byte of the last.)
    byte = expr_from_string(
        "cutlass.Uint8(1) if {_inp} else cutlass.Uint8(0)", _inp=tensor
    )
    return expr_from_string(f"({{_byte}}).bitcast({tgt_dtype_str})", _byte=byte)


@permute_lowering.register_codegen("cute")
def codegen_permute_cute(ctx: LoweringContext, node: Node) -> object:
    from .cute_reshape import codegen_cute_permute

    return codegen_cute_permute(ctx, node)


@stack_lowering.register_codegen("cute")
def codegen_stack_cute(ctx: LoweringContext, node: Node) -> object:
    tensors = node.args[0]
    assert isinstance(tensors, (list, tuple))
    if not tensors:
        raise ValueError("Cannot stack empty tensor list")
    if not all(isinstance(tensor, Node) for tensor in tensors):
        raise exc.BackendUnsupported("cute", "stack inputs")
    if _shape_chain_only_users(node):
        return CuteShapeChainView(node)
    # A stack materialized to a per-thread scalar is only correct when every
    # consumer reads it element-wise (each output element is one stacked
    # element), e.g. a direct store. A reduction or matmul that contracts over
    # the virtual stacked dimension cannot gather the stacked operands from a
    # single per-thread scalar and would silently produce wrong values, so only
    # materialize when the direct consumers are stores (or further shape-chain
    # ops); otherwise keep rejecting the pattern.
    from ...language import memory_ops

    if not all(
        user.op == "call_function"
        and (user.target is memory_ops.store or is_cute_shape_chain_target(user.target))
        for user in node.users
    ):
        raise exc.BackendUnsupported(
            "cute", "virtual shape-chain direct consumers are not yet supported"
        )
    from .cute_reshape import resolve_cute_shape_chain_value

    materialized = resolve_cute_shape_chain_value(ctx, node)
    if materialized is None:
        raise exc.BackendUnsupported(
            "cute", "virtual shape-chain direct consumers are not yet supported"
        )
    return materialized


@expand_lowering.register_codegen("cute")
def codegen_expand_cute(ctx: LoweringContext, node: Node) -> object:
    from .cute_reshape import resolve_cute_shape_chain_value

    tensor = _env_arg(ctx, cast("Node", node.args[0]))
    if isinstance(tensor, CuteShapeChainView):
        if _shape_chain_only_users(node):
            return CuteShapeChainView(node)
        materialized = resolve_cute_shape_chain_value(ctx, node)
        if materialized is None:
            raise exc.BackendUnsupported(
                "cute", "virtual shape-chain direct consumers are not yet supported"
            )
        return materialized
    assert isinstance(tensor, ast.AST)
    return tensor


@bmm_lowering.register_codegen("cute")
@mm_lowering.register_codegen("cute")
def codegen_mm_cute(ctx: LoweringContext, node: Node) -> ast.AST:
    assert not node.kwargs, "matmul kwargs not supported"
    lhs, rhs = map_arg(node.args, lambda arg: _env_arg(ctx, arg))
    assert isinstance(lhs, (ast.AST, CutePackedAffineLoad))
    lhs_node, rhs_node = node.args[:2]
    assert isinstance(lhs_node, Node)
    assert isinstance(rhs_node, Node)
    assert isinstance(rhs, ast.AST)
    rhs, packed_rhs = cute_lower_rhs_for_matmul(ctx.env, lhs, rhs_node, rhs)
    k_block_id = cute_resolve_active_matmul_k_block_id(
        ctx.cg,
        lhs_node.meta["val"].shape[-1],
        rhs_node.meta["val"].shape[-2],
        rhs_node.meta["val"].shape[-1],
        lhs_m_size=lhs_node.meta["val"].shape[-2],
    )
    if k_block_id is None and packed_rhs is not None:
        packed_nodes, _ = packed_rhs
        packed_node = packed_nodes[0]
        k_block_id = cute_resolve_active_block_id(
            ctx.cg, packed_node.meta["val"].shape[0]
        )
    remat = None
    if k_block_id is None and packed_rhs is None:
        remat = cute_rematerialize_rhs_at_contraction_block(ctx, lhs_node, rhs_node)
        if remat is not None:
            rhs, k_block_id = remat
    static_k_extent = (
        None
        if k_block_id is not None
        else cute_static_k_invariant_extent(lhs_node, rhs_node)
    )
    serial_k_extent = (
        None
        if k_block_id is not None or static_k_extent is not None
        else cute_static_serial_matmul_k_extent(lhs_node, rhs_node)
    )
    size_hint = CompileEnvironment.current().size_hint
    k_is_one = (
        _hinted_size(lhs_node.meta["val"].shape[-1], size_hint) == 1
        and _hinted_size(rhs_node.meta["val"].shape[-2], size_hint) == 1
    )
    out_dtype = node.meta["val"].dtype if "val" in node.meta else None
    outer_acc_dtype = cute_outer_accumulator_dtype(node, is_acc_none=True)
    effective_out_dtype = (
        cute_outer_accumulator_out_dtype(out_dtype, outer_acc_dtype)
        if out_dtype is not None
        else None
    )
    if (
        static_k_extent is None
        and serial_k_extent is None
        and k_block_id is None
        and not k_is_one
    ):
        view_result = _serial_mm_from_load_views(ctx, node, effective_out_dtype)
        if view_result is not None:
            return view_result
        raise exc.BackendUnsupported(
            "cute",
            "CuTe scalar matmul fallback requires an active K tile or a K-invariant static shortcut",
        )
    if node.target in (torch.ops.aten.bmm.default, torch.ops.aten.bmm.dtype):
        mma_result = codegen_cute_mma(ctx, node, with_acc=False)
        if mma_result is not None:
            return mma_result
    direct_mma_result = codegen_cute_mma_direct_mm(
        ctx,
        node,
        serial_k_extent=serial_k_extent,
    )
    if direct_mma_result is not None:
        if _requested_tcgen05_flat_role_coordinates(ctx):
            _reject_tcgen05_flat_role_coordinates_fallback()
        # The direct warp-MMA path always yields its fp32 accumulator; round it
        # to the declared (non-fp32) output dtype so a later widening cast
        # observes the same bf16/fp16 result as every other matmul lowering.
        if effective_out_dtype is not None and effective_out_dtype != torch.float32:
            direct_mma_result = cast_ast(direct_mma_result, effective_out_dtype)
        return direct_mma_result
    serial_result = emit_cute_serial_scalar_mm_from_loads(
        ctx,
        lhs_node,
        rhs_node,
        k_extent=serial_k_extent,
        out_dtype=effective_out_dtype,
    )
    if serial_result is not None:
        if _requested_tcgen05_flat_role_coordinates(ctx):
            _reject_tcgen05_flat_role_coordinates_fallback()
        return serial_result
    if serial_k_extent is not None:
        view_result = _serial_mm_from_load_views(ctx, node, effective_out_dtype)
        if view_result is not None:
            return view_result
        raise exc.BackendUnsupported(
            "cute",
            "CuTe direct mm without an active K tile only supports contiguous direct-load operands",
        )
    if _requested_tcgen05_flat_role_coordinates(ctx):
        _reject_tcgen05_flat_role_coordinates_fallback()
    lane_fold_k = cute_synthetic_lane_k_extent(ctx.cg, k_block_id)
    if lane_fold_k is not None:
        assert k_block_id is not None
        fold_result = emit_cute_synthetic_lane_fold_mm(
            ctx.cg,
            lhs_node,
            rhs_node,
            k_block_id=k_block_id,
            k_extent=lane_fold_k,
            acc=None,
            out_dtype=effective_out_dtype,
            acc_dtype=None,
            lhs_dtype=lhs_node.meta["val"].dtype,
            rhs_dtype=rhs_node.meta["val"].dtype,
        )
        if fold_result is None:
            # Operands the fold cannot re-read (a scalar-indexed load view)
            # still fold their full K through the serial load-view lowering.
            fold_result = _serial_mm_from_load_views(ctx, node, effective_out_dtype)
        if fold_result is not None:
            return fold_result
        raise exc.BackendUnsupported("cute", _SYNTHETIC_LANE_FOLD_UNSUPPORTED)
    if remat is not None:
        # A collective or a lane fold above uses its own operands.
        from .view_ops import record_rereads

        record_rereads(ctx.cg, rhs_node)
    return _emit_cute_matmul(
        ctx.cg,
        lhs,
        rhs,
        accumulate_in_lane_loop=not cute_outer_accumulates_result(
            node, is_acc_none=True
        ),
        k_block_id=k_block_id,
        static_k_extent=static_k_extent,
        out_dtype=effective_out_dtype,
        lhs_dtype=lhs_node.meta["val"].dtype,
        rhs_dtype=rhs_node.meta["val"].dtype,
        lhs_node=lhs_node,
        rhs_node=rhs_node,
        fx_node=node,
    )


def _hinted_size(
    size: int | torch.SymInt, size_hint: Callable[[int | torch.SymInt], int]
) -> int:
    """``size`` as an int, through the environment's ``size_hint``."""
    hinted_size = size_hint(size)
    assert isinstance(hinted_size, int)
    return hinted_size


def _codegen_fused_mm_add_cute(
    ctx: LoweringContext, node: Node, *, batched: bool
) -> ast.AST:
    """Shared ``aten.addmm`` / ``aten.baddbmm`` lowering (``batched`` selects
    the baddbmm-only N-collapse fold and its error text)."""
    from .cute_mma import codegen_cute_mma
    from .tcgen05.fixed_n import is_suppressed_interleaved_partner

    cute_state = ctx.cg.device_function.cute_state
    if (
        not batched
        and cute_state.tcgen05.matmul_fx_nodes
        and isinstance(node.args[0], Node)
        and is_suppressed_interleaved_partner(
            ctx.cg.device_function.codegen.codegen_graphs,
            node,
            committed_anchors=cute_state.tcgen05.matmul_fx_nodes,
        )
    ):
        return cast("ast.AST", _env_arg(ctx, node.args[0]))
    result = codegen_cute_mma(ctx, node, with_acc=True)
    if result is not None:
        return result
    if _requested_tcgen05_flat_role_coordinates(ctx):
        _reject_tcgen05_flat_role_coordinates_fallback()
    acc, lhs, rhs = map_arg(node.args, lambda arg: _env_arg(ctx, arg))
    assert isinstance(acc, ast.AST)
    assert isinstance(lhs, (ast.AST, CutePackedAffineLoad, CutePackedTerms))
    acc_node = node.args[0]
    lhs_node = node.args[1]
    rhs_node = node.args[2]
    assert isinstance(acc_node, Node)
    assert isinstance(lhs_node, Node)
    assert isinstance(rhs_node, Node)
    assert isinstance(rhs, (ast.AST, CutePackedTerms))
    rhs, packed_rhs = cute_lower_rhs_for_matmul(ctx.env, lhs, rhs_node, rhs)
    k_block_id = cute_resolve_active_matmul_k_block_id(
        ctx.cg,
        lhs_node.meta["val"].shape[-1],
        rhs_node.meta["val"].shape[-2],
        rhs_node.meta["val"].shape[-1],
        lhs_m_size=lhs_node.meta["val"].shape[-2],
    )
    if k_block_id is None and packed_rhs is not None:
        packed_nodes, _ = packed_rhs
        packed_node = packed_nodes[0]
        k_block_id = cute_resolve_active_block_id(
            ctx.cg, packed_node.meta["val"].shape[0]
        )
    static_k_extent = (
        None
        if k_block_id is not None
        else cute_static_k_invariant_extent(lhs_node, rhs_node)
    )
    from .collective_matmul import mark_collective_matmul

    collective = mark_collective_matmul(
        ctx, node, k_block_id=k_block_id, lhs=lhs, rhs=rhs, acc=acc
    )
    if collective is not None:
        return collective
    size_hint = CompileEnvironment.current().size_hint
    k_is_one = (
        _hinted_size(lhs_node.meta["val"].shape[-1], size_hint) == 1
        and _hinted_size(rhs_node.meta["val"].shape[-2], size_hint) == 1
    )
    if static_k_extent is None and k_block_id is None and not k_is_one:
        view_result = _serial_mm_from_load_views(
            ctx, node, node.meta["val"].dtype, acc=acc
        )
        if view_result is not None:
            return view_result
        raise exc.BackendUnsupported(
            "cute",
            "CuTe scalar matmul fallback requires an active K tile or a K-invariant static shortcut",
        )
    if batched:
        n_collapse_result = _maybe_codegen_cute_baddbmm_n_collapse(
            ctx,
            node,
            lhs=lhs,
            acc=acc,
            lhs_node=lhs_node,
            rhs_node=rhs_node,
            acc_node=acc_node,
            k_block_id=k_block_id,
            static_k_extent=static_k_extent,
        )
        if n_collapse_result is not None:
            return n_collapse_result
    lane_fold_k = cute_synthetic_lane_k_extent(ctx.cg, k_block_id)
    if lane_fold_k is not None:
        assert k_block_id is not None
        fold_result = emit_cute_synthetic_lane_fold_mm(
            ctx.cg,
            lhs_node,
            rhs_node,
            k_block_id=k_block_id,
            k_extent=lane_fold_k,
            acc=acc,
            out_dtype=node.meta["val"].dtype if "val" in node.meta else None,
            acc_dtype=acc_node.meta["val"].dtype,
            lhs_dtype=lhs_node.meta["val"].dtype,
            rhs_dtype=rhs_node.meta["val"].dtype,
        )
        if fold_result is None:
            fold_result = _serial_mm_from_load_views(
                ctx, node, node.meta["val"].dtype, acc=acc
            )
        if fold_result is not None:
            return fold_result
        raise exc.BackendUnsupported("cute", _SYNTHETIC_LANE_FOLD_UNSUPPORTED)
    return _emit_cute_matmul(
        ctx.cg,
        lhs,
        rhs,
        k_block_id=k_block_id,
        static_k_extent=static_k_extent,
        acc=acc,
        acc_dtype=acc_node.meta["val"].dtype,
        lhs_dtype=lhs_node.meta["val"].dtype,
        rhs_dtype=rhs_node.meta["val"].dtype,
        lhs_node=lhs_node,
        rhs_node=rhs_node,
        acc_node=acc_node,
        fx_node=node,
    )


@addmm_lowering.register_codegen("cute")
def codegen_addmm_cute(ctx: LoweringContext, node: Node) -> ast.AST:
    assert not node.kwargs, "addmm kwargs not supported"
    return _codegen_fused_mm_add_cute(ctx, node, batched=False)


def _cute_baddbmm_result_reduced_over_block(
    node: Node,
    n_block_id: int,
) -> bool:
    """Whether *node*'s collapsed result is summed away over *n_block_id*.

    The matmul's M (lhs free) and N (rhs free) axes collapse to ``n_block_id``,
    so the standard fallback would compute only the diagonal.  Folding the N
    reduction into the matmul (layout A) is correct *only* when N is genuinely
    reduced out downstream.  This guard requires:

    * ``n_block_id`` is a reduction block (allocated for a ``sum`` /
      reduction), and a reduction node over it exists somewhere in the device
      IR (the ``.sum(-1)``), and
    * the baddbmm result does not escape to any non-passthrough consumer in its
      own graph - either it is consumed only by a same-graph reduction over the
      block, or it is purely loop-carried (its only users are the graph output
      and/or pure casts), so the carried value reaches the downstream reduction.

    Returns ``False`` otherwise, leaving the (unchanged) standard path.
    """
    from ...language._tracing_ops import _new_var
    from ..host_function import HostFunction
    from ..inductor_lowering import ReductionLowering

    env = CompileEnvironment.current()
    canonical_block_id = getattr(env, "canonical_block_id", lambda block_id: block_id)
    target_canonical = canonical_block_id(n_block_id)

    if not env.block_sizes[n_block_id].reduction:
        return False

    # A reduction over the (canonical) N block must exist in the device IR.
    device_ir = HostFunction.current().device_ir
    has_block_reduction = False
    for graph_info in getattr(device_ir, "graphs", ()):
        graph = getattr(graph_info, "graph", None)
        if not isinstance(graph, torch.fx.Graph):
            continue
        for other in graph.nodes:
            lowering = other.meta.get("lowering")
            if (
                isinstance(lowering, ReductionLowering)
                and canonical_block_id(lowering.block_index) == target_canonical
            ):
                has_block_reduction = True
                break
        if has_block_reduction:
            break
    if not has_block_reduction:
        return False

    passthrough = {
        torch.ops.aten.clone.default,
        torch.ops.aten.detach.default,
        torch.ops.aten.to.dtype,
        torch.ops.prims.convert_element_type.default,
        _new_var,
    }

    # Walk forward inside the baddbmm's own graph; the result must not reach any
    # non-passthrough consumer other than a reduction over the block or the
    # graph output (loop carry).
    seen: set[Node] = set()
    stack: list[Node] = [node]
    while stack:
        cur = stack.pop()
        for user in cur.users:
            if not isinstance(user, Node) or user in seen:
                continue
            seen.add(user)
            if len(seen) > 64:
                return False
            if user.op == "output":
                continue
            lowering = user.meta.get("lowering")
            if (
                isinstance(lowering, ReductionLowering)
                and canonical_block_id(lowering.block_index) == target_canonical
            ):
                continue
            if user.op == "call_function" and user.target in passthrough:
                stack.append(user)
                continue
            return False
    return True


def _maybe_codegen_cute_baddbmm_n_collapse(
    ctx: LoweringContext,
    node: Node,
    *,
    lhs: ast.AST | CutePackedAffineLoad,
    acc: ast.AST,
    lhs_node: Node,
    rhs_node: Node,
    acc_node: Node,
    k_block_id: int | None,
    static_k_extent: int | None,
) -> ast.AST | None:
    """Layout (A) for a static-M==N-collapse baddbmm reduced over N.

    See ``cute_static_mn_collapse_n_block_id`` /
    ``_emit_cute_matmul_n_collapse``.  Returns ``None`` (caller keeps the
    standard path) unless the tightly-gated pattern holds: the lhs M axis and
    rhs N axis share a block id and the result is summed away over that block.
    """
    if not isinstance(lhs, ast.AST):
        return None
    n_block_id = cute_static_mn_collapse_n_block_id(ctx.cg, lhs_node, rhs_node)
    if n_block_id is None:
        return None
    if not _cute_baddbmm_result_reduced_over_block(node, n_block_id):
        return None
    env = CompileEnvironment.current()
    size_hint = getattr(env, "size_hint", None)
    n_size = rhs_node.meta["val"].shape[-1]
    n_extent = size_hint(n_size) if callable(size_hint) else int(n_size)
    if not isinstance(n_extent, int) or n_extent <= 0:
        return None

    def rhs_at_n(n_var: str) -> ast.AST:
        rematerialized = cute_rematerialize_rhs_at_index_override(
            ctx, rhs_node, n_block_id, n_var
        )
        if rematerialized is None:
            raise exc.BackendUnsupported(
                "cute",
                "CuTe static-MN-collapse baddbmm could not re-materialize the rhs "
                "at the serial N index",
            )
        return rematerialized

    result = _emit_cute_matmul_n_collapse(
        ctx.cg,
        lhs,
        rhs_at_n=rhs_at_n,
        n_extent=n_extent,
        k_block_id=k_block_id,
        static_k_extent=static_k_extent,
        acc=acc,
        acc_dtype=acc_node.meta["val"].dtype,
        lhs_dtype=lhs_node.meta["val"].dtype,
        rhs_dtype=rhs_node.meta["val"].dtype,
        lhs_node=lhs_node,
        rhs_node=rhs_node,
    )
    from .completed_matmul_sum import record_completed_matmul_sum

    record_completed_matmul_sum(ctx.cg, node, n_block_id, n_extent, result)
    return result


@baddbmm_lowering.register_codegen("cute")
def codegen_baddbmm_cute(ctx: LoweringContext, node: Node) -> ast.AST:
    assert not node.kwargs, "baddbmm kwargs not supported"
    return _codegen_fused_mm_add_cute(ctx, node, batched=True)


def _cute_compacted_tile_begin_lane_expr(
    ctx: LoweringContext,
    source_node: Node,
    start: object,
    step: object,
    dtype: torch.dtype,
    length: int | None,
) -> ast.AST | None:
    """Resolve ``hl.arange(block // F)`` to the tile-local lane ``lane // F``.

    Handles the compacted sub-block store ``out[tile.begin + hl.arange(block //
    F)] = split_result`` where the value is a spread/compacted tile whose element
    on lane ``t`` is the ``t // F`` piece. The arange must contribute only the
    tile-local coordinate ``lane // F`` because ``tile.begin`` is added
    explicitly; resolving it to the global ``index_var // F`` would fold the
    tile's offset in twice. Returns ``None`` unless the pattern matches.
    """
    from ..generate_ast import GenerateAST
    from .cute_reshape import _get_block_local_coord
    from .iota_utils import cute_free_arange_compacted_tile_begin_factor

    assert isinstance(ctx.cg, GenerateAST)
    cg = ctx.cg
    match = cute_free_arange_compacted_tile_begin_factor(source_node, cg)
    if match is None:
        return None
    # A packed slice copied to an explicit offset range has a lane of
    # its own. Only use the tile quotient when the other end of the
    # copy does not already give the index a free coordinate.
    if cute_free_arange_lanes(cg).shares_range(source_node):
        return None
    block_id, factor = match
    local_coord = _get_block_local_coord(cg, block_id)
    if local_coord is None:
        return None
    expr = f"({local_coord}) // cutlass.Int32({factor})"
    return _wrap_iota_coord_expr(ctx, expr, start, step, dtype, length)


def _cute_ranges_along(node: Node, dim: int) -> set[Node]:
    """The ``hl.arange`` nodes that the index tensor ``node`` provably varies
    with along its dim ``dim``.

    This is the walk of ``_cute_constant_along`` over (value, dim) pairs
    (``_cute_constant_along_needs``: a reshape that keeps the dims, an
    ``expand``, a subscript of slices, a pointwise op, whose operands line up
    from the right), which here collects the ranges it ends at.  A dim that
    provably holds one element has no range (a range of one element among
    them: it holds its start on every thread and takes no coordinate), and
    neither has a value that no rule sees through (a load, a host tensor).
    """
    ranges: set[Node] = set()
    pending: list[tuple[object, int]] = [(node, dim)]
    seen: set[tuple[Node, int]] = set()
    while pending:
        value, value_dim = pending.pop()
        if not isinstance(value, Node) or (value, value_dim) in seen:
            continue
        seen.add((value, value_dim))
        needs = _cute_constant_along_needs(value, value_dim)
        if needs == []:
            continue
        if value.target is torch.ops.prims.iota.default:
            ranges.add(value)
        else:
            pending.extend(needs or ())
    return ranges


def _cute_refuse_ranges_of_one_broadcast_dim(source_node: Node) -> None:
    """Refuse the free range ``source_node`` where a load or store broadcasts
    its index tensor together with one made of another ``hl.arange``, and
    both vary along one dim of the broadcast shape with their ranges:
    ``x[tile, a, b, c]`` with ``a`` of two dims reads element ``j`` of the
    last dim at ``b[j]`` and ``c[j]``.

    The two ranges would have to run on one thread coordinate.  Two ranges
    that index one load or store never do: where their keys are the same,
    the claim check of ``_cute_free_arange_axis_expr`` refuses the second,
    and otherwise each has a coordinate of its own (a thread axis, or the one
    an earlier lowering gave the other).  A thread ``(j1, j2)`` would hold
    ``x[.., b[j1], c[j2]]``, and whatever reads the value would read other
    elements than the access names.

    A partner is an entry that the other range reaches as an index of this
    access (``cute_free_arange_memory_index_positions``: through the ops a
    range's coordinate is followed through) and that varies with it along
    the dim (``_cute_ranges_along``).  An index tensor that holds one element
    along the dim, or varies along it with this range alone (``rows +
    offsets[cols]`` beside ``cols``), is none.  Neither is one that another
    range reaches only through a value (``offsets[hl.arange(4)]``,
    ``torch.abs``): FreeArangeLanes can join those positions through the
    value without assigning two index entries to the same synthetic key.
    """
    env = CompileEnvironment.current()
    for access, position in cute_free_arange_memory_index_positions(source_node):
        entries = access.args[1]
        assert isinstance(entries, (list, tuple))
        values = [
            entry.meta.get("val") if isinstance(entry, Node) else entry
            for entry in entries
        ]
        tensors = [
            entry
            for entry in entries
            if isinstance(entry, Node)
            and isinstance(entry.meta.get("val"), torch.Tensor)
        ]
        if len(tensors) < 2 or not env.should_broadcast_tensor_indexers(values):
            continue
        mine = entries[position]
        for sized_by in env.tensor_indexer_broadcast_sources(
            [entry.meta["val"] for entry in tensors]
        ):
            along = [
                (tensors[which], _cute_ranges_along(tensors[which], dim))
                for which, dim in sized_by
            ]
            if not any(
                entry is mine and source_node in ranges for entry, ranges in along
            ):
                continue
            for entry, ranges in along:
                if entry is mine:
                    continue
                for other in ranges - {source_node}:
                    if any(
                        user is access and entries[at] is entry
                        for user, at in cute_free_arange_memory_index_positions(other)
                    ):
                        raise exc.BackendUnsupported(
                            "cute",
                            "two hl.arange() index tensors of one load/store "
                            "run along one dim of the shape they broadcast to "
                            "on different thread coordinates; the SIMT "
                            "lowering has no one coordinate for both (index "
                            "the dim through one range)",
                        )


def _cute_free_arange_axis_expr(
    cg: GenerateAST,
    source_node: Node,
    length_hint: int | None,
    start: object,
    step: object,
) -> str | None:
    """Place a free ``hl.arange`` on a stored tile or a synthetic thread axis.

    An index can reach memory through any member of its positional
    class, including a value computed in another graph. Where the class
    has no memory position, retain the direct index lookup.
    """
    from .cute_reshape import _get_block_local_coord

    if not isinstance(length_hint, int) or length_hint <= 0:
        return None
    # The synthetic axis is keyed by the arange dim's positional lane class
    # (``FreeArangeLanes``): the dims that meet in the kernel's values share
    # one axis whatever their start and step, so a value loaded on a lane is
    # stored back at the same position (``out[t, hl.arange(2, 7)] =
    # x[t, hl.arange(1, 6)]``), while the dims of one value stay distinct.
    lanes = cute_free_arange_lanes(cg)
    root = lanes.root(source_node)
    key: tuple[object, ...] | None = (root, length_hint) if root is not None else None
    claim = key
    if root is None or lanes.indexes_matrix_operand(source_node):
        # Keep the scalar matmul fallback's conservative check on two
        # operand loads with the same indexed dimension. Their positions
        # alone do not prove the fallback can rematerialize both operands.
        # Outside the model this is also the key for axis allocation.
        dim_key = cute_free_arange_indexed_dim_key(source_node, cg)
        if dim_key is not None:
            claim = (
                dim_key,
                length_hint,
                _arange_endpoint_key(start),
                _arange_endpoint_key(step),
            )
            if key is None:
                key = claim
    if key is None:
        return None
    _cute_refuse_ranges_of_one_broadcast_dim(source_node)
    # The first-use key can collide for the rows and columns of one
    # store, reading or writing only its diagonal.
    # One arange reaching two index dims of a single access is the same
    # collapse: Helion indexes two tensor entries as a cartesian tile, so
    # ``x[r.unsqueeze(1), r.unsqueeze(0)]`` and ``x[r + 1, r + 2]`` both need a
    # second lane coordinate that this arange's one axis cannot provide.
    positions = cute_codegen_state(cg).synthetic_arange_access_positions
    claimed: set[Node] = set()
    for access, position in cute_free_arange_memory_index_positions(source_node):
        if (
            access in claimed
            or positions.setdefault((access, claim), position) != position
        ):
            raise exc.BackendUnsupported(
                "cute",
                "two index dims of one load/store share a free hl.arange lane; "
                "the SIMT lowering addresses one lane coordinate per thread axis",
            )
        claimed.add(access)
    block = (
        lanes.stored_grid_axis(cg, source_node, length_hint)
        if root is not None
        else None
    )
    coord = _get_block_local_coord(cg, block) if block is not None else None
    if coord is None:
        coord = allocate_arange_coord(cg, key, length_hint)
    if coord is not None:
        # Use the whole position, including any serial lane. A sibling
        # branch can require more threads than this range has elements.
        lanes.record_coordinate(cg, source_node, None, f"({coord}) < {length_hint}")
    return coord


def _arange_endpoint_key(value: object) -> object:
    if isinstance(value, int):
        return value
    if isinstance(value, torch.SymInt):
        return str(value._sympy_())
    return repr(value)


def _wrap_iota_coord_expr(
    ctx: LoweringContext,
    coord_expr: str,
    start: object,
    step: object,
    dtype: torch.dtype,
    length: int | None,
) -> ast.AST:
    """Apply ``start``/``step``/``dtype`` to a per-thread iota coordinate."""
    expr = coord_expr
    if dtype != torch.int32 and range_passes_int32(length, start, step):
        # The coordinate is Int32, and its sum would wrap ahead of the cast.
        expr = f"cutlass.Int64({expr})"
    if step != 1:
        expr = f"{{step}} * ({expr})"
    if start != 0:
        expr = f"{{start}} + ({expr})"
    if dtype != torch.int32:
        expr = cute_cast_text(
            expr, CompileEnvironment.current().backend.dtype_str(dtype)
        )
    return expr_from_string(
        expr,
        start=ctx.to_ast(start),
        step=ctx.to_ast(step),
    )


def _cute_inactive_loop_block_coord(
    cg: GenerateAST, block_id: int, source: Node, length: int | None
) -> str | None:
    """The lane coordinate of ``block_id`` where its device loop is not running.

    A value with a dim of that block keeps it on the loop's thread axis, as
    the accumulator ``acc = hl.zeros([tile_m, bn])`` of ``for tile_n in
    hl.tile(n, block_size=bn)`` does after the loop, so ``out[tile_m, 0:bn] =
    acc`` must index the range by that axis rather than by a synthetic one.
    A rolled reduction must cover the full ``length`` outside its sweep.
    An atomic-only index is traversed by the atomic itself. Return ``None``
    for it or when no strategy of this grid owns the block.
    """
    from ..reduction_strategy import LoopedReductionStrategy

    tile_strategy = cg.device_function.tile_strategy
    grid_state = cg.current_grid_state
    axis = tile_strategy.thread_axis_for_block_id(block_id)
    if grid_state is None:
        return None
    owners = [s for s in tile_strategy.strategies if block_id in s.block_ids]
    if not owners or not tile_strategy.strategies_can_coexecute(
        grid_state.strategy, owners[0]
    ):
        return None
    extent = tile_strategy.thread_extent_for_block_id(block_id)
    if (
        isinstance(owners[0], LoopedReductionStrategy)
        and length is not None
        and (extent is None or extent < length)
    ):
        if cute_iota_has_atomic_tensor_index_only_users(source, cg):
            return None
        raise exc.BackendUnsupported(
            "cute",
            f"hl.arange() of length {length} outside a rolled reduction "
            "needs one thread per element",
        )
    if axis is None:
        return None
    if len(
        owners[0].block_ids
    ) != 1 or extent != cg.device_function.resolved_block_size(block_id):
        # Outside its loop, a value of the block has one register per
        # thread: a lane loop or a multi-block layout has no coordinate for
        # each of its elements there.
        raise exc.BackendUnsupported(
            "cute",
            f"a slice or hl.arange() over block_id={block_id} read outside its "
            "device loop, where each thread holds several elements of the block "
            "in one value (a lane loop or a multi-block tile)",
        )
    return f"cutlass.Int32(cute.arch.thread_idx()[{axis}])"


def _cute_iota_expr(
    ctx: LoweringContext,
    *,
    source_node: Node,
    length_arg: object,
    start: object = 0,
    step: object = 1,
    dtype_arg: object = None,
) -> object:
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import statements_that_rebind
    from ..generate_ast import GenerateAST
    from ..host_function import HostFunction
    from ..reduction_strategy import LoopedReductionStrategy
    from ..tile_strategy import _stepped_grid_block
    from .cute_reshape import _get_block_local_coord
    from .cute_reshape import _get_dim_local_coord
    from .cute_reshape import _grid_local_coord_expr
    from .cute_reshape import _resolve_dim_block_id
    from .cute_reshape import _resolve_tile_extent

    assert isinstance(ctx.cg, GenerateAST)
    cg = ctx.cg
    dtype = (
        dtype_arg
        if isinstance(dtype_arg, torch.dtype)
        else CompileEnvironment.current().index_dtype
    )

    env = CompileEnvironment.current()
    length_hint: int | None = None
    if isinstance(length_arg, (int, torch.SymInt)):
        length_hint = _resolve_tile_extent(length_arg, env, cg.device_function.config)

    def wrap(coord: str, block: int | None = None) -> ast.AST:
        if (
            block is not None
            and env.block_sizes[block].reduction
            and isinstance(length_arg, int)
            and length_arg > 1
        ):
            # Keep the position before applying start, step or arithmetic.
            # In particular an index that counts backwards cannot be bounded
            # by an upper bound on the resulting address.
            if source_node in cute_codegen_state(cg).padded_range_blocks:
                bound = f"{env.index_type()}({coord}) < {length_arg}"
                # A branch or loop may update the range. Give it its
                # own variable so it cannot overwrite the index used by
                # the length mask and the stack selector.
                if HostFunction.current().compiler_state.updates_in_place or any(
                    statements_that_rebind(source_node, cg.get_graph)
                ):
                    coord = f"cutlass.Int32({coord})"
            elif cg.active_device_loops.get(block):
                bound = None
            else:
                bound = f"({coord}) < {length_arg}"
            cute_free_arange_lanes(cg).record_coordinate(cg, source_node, block, bound)
        return _wrap_iota_coord_expr(ctx, coord, start, step, dtype, length_hint)

    if (rolled := rolled_reduction_iota_index(ctx, source_node)) is not None:
        # The thread's position in the whole reduction dim; its block-local
        # coordinate would restart the range at every chunk.
        return wrap(rolled, env.resolve_block_id(source_node.meta["val"].size(0)))

    if isinstance(length_arg, int) and length_arg == 1:
        # A one-element range (``hl.arange(1)``, the literal broadcast
        # coordinate of a unit tile such as the flex example's batch / head
        # vectors) has no element coordinate in the SIMT lowering: a size-1
        # dim is a scalar, so the range is its ``start``.
        expr = "{start}"
        if dtype != torch.int32:
            expr = cute_cast_text(expr, env.backend.dtype_str(dtype))
        return expr_from_string(expr, start=ctx.to_ast(start))

    def active_iota_expr() -> ast.AST | None:
        active_block_ids: list[int] = []
        graph_block_ids = [
            graph_info.block_ids
            for graph_info in cg.codegen_graphs
            if isinstance(graph_info, ForLoopGraphInfo)
            and graph_info.graph is source_node.graph
        ]
        if len(graph_block_ids) == 1:
            active_block_ids = [
                candidate
                for candidate in graph_block_ids[0]
                if cg.active_device_loops.get(candidate)
            ]
        if not active_block_ids and cg.current_grid_state is not None:
            active_block_ids = list(cg.current_grid_state.block_ids)
        if not active_block_ids:
            active_block_ids = [
                candidate
                for candidate, loops in cg.active_device_loops.items()
                if loops
            ]
        if not active_block_ids:
            return None

        def local_expr_and_extent(
            candidate: int,
        ) -> tuple[str | None, int | None]:
            loops = cg.active_device_loops.get(candidate)
            if loops:
                loop_state = loops[-1]
                thread_axis = loop_state.block_thread_axes.get(candidate)
                if thread_axis is None:
                    return None, None
                local_expr = _grid_local_coord_expr(cg, candidate, thread_axis)
                elements_per_thread_fn = getattr(
                    loop_state.strategy, "_elements_per_thread_for_block", None
                )
                elements_per_thread = (
                    elements_per_thread_fn(candidate)
                    if callable(elements_per_thread_fn)
                    else 1
                )
                if not isinstance(elements_per_thread, int):
                    return local_expr, None
                return (
                    local_expr,
                    loop_state.thread_axis_sizes.get(thread_axis, 1)
                    * elements_per_thread,
                )
            if cg.current_grid_state is not None:
                thread_axis = cg.current_grid_state.block_thread_axes.get(candidate)
                if thread_axis is None:
                    return None, None
                local_expr = _grid_local_coord_expr(cg, candidate, thread_axis)
                elements_per_thread_fn = getattr(
                    cg.current_grid_state.strategy,
                    "_elements_per_thread_for_block",
                    None,
                )
                elements_per_thread = (
                    elements_per_thread_fn(candidate)
                    if callable(elements_per_thread_fn)
                    else 1
                )
                if not isinstance(elements_per_thread, int):
                    return local_expr, None
                return (
                    local_expr,
                    cg.current_grid_state.thread_axis_sizes.get(thread_axis, 1)
                    * elements_per_thread,
                )
            return None, None

        matched: list[tuple[int, str]] = []
        for candidate in active_block_ids:
            # The range counts from 0 along an axis matched by its block size,
            # so it is the axis' block-local coordinate: the axis index would
            # add the offset of this program's (or loop iteration's) block.
            expr = _get_block_local_coord(cg, candidate)
            if expr is None:
                continue

            candidate_size = cg.device_function.resolved_block_size(candidate)
            # A grid step is the distance between iterations. Each
            # iteration has just one index and no lanes for a range.
            if _stepped_grid_block(candidate, candidate_size):
                continue
            if (
                not isinstance(candidate_size, int)
                or candidate_size <= 0
                or not isinstance(length_hint, int)
                or length_hint <= 0
            ):
                continue
            if candidate_size == length_hint:
                matched.append((candidate, expr))
            elif candidate_size % length_hint == 0:
                matched.append(
                    (candidate, f"({expr}) // {candidate_size // length_hint}")
                )
            else:
                local_expr, local_extent = local_expr_and_extent(candidate)
                if (
                    local_expr is not None
                    and isinstance(local_extent, int)
                    and local_extent > 0
                ):
                    if local_extent == length_hint:
                        matched.append((candidate, local_expr))
                    elif local_extent % length_hint == 0:
                        matched.append(
                            (
                                candidate,
                                f"({local_expr}) // {local_extent // length_hint}",
                            )
                        )
        if len(matched) != 1:
            return None
        _, expr = matched[0]
        return wrap(expr)

    block_id = env.resolve_block_id(length_arg)
    original_block_id = block_id
    if block_id is None:
        if (affine_range := match_cute_affine_range_iota(source_node)) is not None:
            return affine_range
    elif (
        env.block_sizes[block_id].reduction
        and isinstance(length_arg, int)
        and (tile := cute_range_tile(cg, source_node, length_arg)) is not None
    ):
        # The reduction has this length by coincidence.
        size = cg.device_function.resolved_block_size(tile)
        if size != length_arg:
            raise exc.BackendUnsupported(
                "cute", f"hl.arange() of length {length_arg} along a tile of {size}"
            )
        coord = _get_block_local_coord(cg, tile)
        if coord is None:
            raise exc.BackendUnsupported(
                "cute", "hl.arange() along a tile whose loop has not started"
            )
        return wrap(coord)
    if (
        compacted := _cute_compacted_tile_begin_lane_expr(
            ctx, source_node, start, step, dtype, length_hint
        )
    ) is not None:
        return compacted
    if "val" in source_node.meta:
        fake_val = source_node.meta["val"]
        if isinstance(fake_val, torch.Tensor) and fake_val.ndim == 1:
            length_hint = _resolve_tile_extent(
                fake_val.shape[0], env, cg.device_function.config
            )
            if length_hint == 1:
                # A one-element range holds only ``start``.  Matching an active
                # axis of extent one would read that axis' global index.
                return wrap("cutlass.Int32(0)")
            if (
                block_id is not None
                and isinstance(length_hint, int)
                and env.block_sizes[block_id].reduction
                and not cg.active_device_loops.get(block_id)
                and any(
                    isinstance(s, LoopedReductionStrategy) and block_id in s.block_ids
                    for s in cg.device_function.tile_strategy.strategies
                )
                and cute_range_reaches_rolled_reduction(
                    cg, source_node, block_id, length_hint
                )
                and (
                    coord := _cute_inactive_loop_block_coord(
                        cg, block_id, source_node, length_hint
                    )
                )
                is not None
            ):
                # Check the whole carried range before trying the grid by
                # size. A row tile can have that same size by coincidence,
                # and is the right axis for a range the reduction never reads.
                return wrap(coord, block_id)
            if block_id is None or isinstance(length_arg, int):
                lanes = cute_free_arange_lanes(cg)
                if (
                    (owner := lanes.block(source_node, 0)) is not None
                    and owner != block_id
                    and env.block_sizes[owner].reduction
                    and (coord := _get_block_local_coord(cg, owner)) is not None
                ):
                    # A symbolic slice binds the range through the access
                    # position that consumes its values.
                    return wrap(coord, owner)
                # A length computed from a block size can be an FX
                # expression. Its tensor still names the owning block.
                # It only needs another axis beside that very block.
                if block_id is None:
                    block_id = env.get_block_id(fake_val.shape[0])
                if (
                    block_id is None or lanes.beside(source_node, block_id)
                ) and lanes.root(source_node) is not None:
                    if (
                        block_id is None
                        and isinstance(length_arg, int)
                        and (
                            idle := lanes.unused_grid_axis(cg, source_node, length_arg)
                        )
                        is not None
                        and (coord := _get_block_local_coord(cg, idle)) is not None
                    ):
                        lanes.record_coordinate(
                            cg, source_node, None, f"({coord}) < {length_arg}"
                        )
                        return wrap(coord)
                    # Reuse the lanes of a persistent padded reduction
                    # when no other axis of this access needs them. An
                    # extra thread axis would repeat each store once per
                    # reduction lane.
                    if (
                        block_id is None
                        and isinstance(length_hint, int)
                        and (
                            padded := lanes.padded_block(
                                cg, source_node, 0, length_hint
                            )
                        )
                        is not None
                        and cg.active_device_loops.get(padded)
                    ):
                        cute_codegen_state(cg).padded_range_blocks[source_node] = padded
                        return wrap(cg.index_var(padded), padded)
                    if (
                        synthetic := _cute_free_arange_axis_expr(
                            cg, source_node, length_hint, start, step
                        )
                    ) is not None:
                        return wrap(synthetic)
            local_coord = _get_dim_local_coord(cg, fake_val, 0)
            if local_coord != "cutlass.Int32(0)":
                return wrap(local_coord, _resolve_dim_block_id(cg, fake_val, 0))
            if block_id is None:
                block_id = env.resolve_block_id(fake_val.shape[0])
            if block_id is None and isinstance(fake_val.shape[0], torch.SymInt):
                extent_expr = fake_val.shape[0].node._expr
                if isinstance(extent_expr, sympy.Expr) and any(
                    env.get_block_id(symbol) is not None
                    for symbol in extent_expr.free_symbols
                ):
                    # Matching an unrelated axis by its selected integer size
                    # loses the symbolic owner of a derived tile dimension.
                    raise exc.BackendUnsupported(
                        "cute",
                        "iota of a derived tile extent requires a proven active coordinate",
                    )
            if block_id is None and cg.current_grid_state is not None:
                grid_candidates = [
                    candidate
                    for candidate in cg.current_grid_state.block_ids
                    if isinstance(length_hint, int)
                    and isinstance(
                        cg.device_function.resolved_block_size(candidate),
                        int,
                    )
                    and cg.device_function.resolved_block_size(candidate) == length_hint
                ]
                if len(grid_candidates) == 1:
                    block_id = grid_candidates[0]
            if (
                block_id is None
                and (
                    padded := cute_padded_range_reduction_block(
                        cg, source_node, length_hint
                    )
                )
                is not None
            ):
                block_id = padded
                cute_codegen_state(cg).padded_range_blocks[source_node] = padded
    if block_id is None:
        if (active_expr := active_iota_expr()) is not None:
            return active_expr
        if (
            cute_iota_has_atomic_tensor_index_only_users(source_node, cg)
            and isinstance(start, int)
            and isinstance(step, int)
        ):
            return expr_from_string(
                "cute.make_identity_tensor({length})",
                length=ctx.to_ast(length_arg),
            )
        if (
            synthetic := _cute_free_arange_axis_expr(
                cg, source_node, length_hint, start, step
            )
        ) is not None:
            return wrap(synthetic)
        raise exc.BackendUnsupported(
            "cute",
            "hl.arange() requires an active tile/reduction axis in cute kernels",
        )
    resolved_block_id = env.resolve_codegen_block_id(block_id, cg, source_node.graph)
    candidate_block_ids = [resolved_block_id]
    if (
        original_block_id is not None
        and original_block_id != resolved_block_id
        and original_block_id not in candidate_block_ids
    ):
        candidate_block_ids.append(original_block_id)

    expr: str | None = None
    active_block_id: int | None = None
    for candidate_block_id in candidate_block_ids:
        loops = cg.active_device_loops.get(candidate_block_id)
        if loops:
            expr = loops[-1].strategy.index_var(candidate_block_id)
        elif (
            cg.current_grid_state is not None
            and candidate_block_id in cg.current_grid_state.block_ids
        ):
            expr = cg.current_grid_state.strategy.index_var(candidate_block_id)
        else:
            continue
        if not env.block_sizes[candidate_block_id].reduction:
            # A reduction axis allocated for the range's extent walks all of
            # it (a rolled loop included), so its index is the range.  A tile
            # axis holds one block of a larger space: the range counts from
            # the block's first element, its block-local coordinate.
            expr = _get_block_local_coord(cg, candidate_block_id)
        active_block_id = candidate_block_id
        break
    block_id = resolved_block_id if active_block_id is None else active_block_id

    if expr is None:
        thread_axis: int | None = None
        if cg.current_grid_state is not None:
            thread_axis = cg.current_grid_state.block_thread_axes.get(block_id)
        if thread_axis is None:
            for loops_for_block in cg.active_device_loops.values():
                for loop_state in loops_for_block:
                    block_axes = getattr(loop_state, "block_thread_axes", {})
                    if isinstance(block_axes, dict) and block_id in block_axes:
                        thread_axis = block_axes[block_id]
                        break
                if thread_axis is not None:
                    break
        if thread_axis is not None:
            expr = _grid_local_coord_expr(cg, block_id, thread_axis)
        elif (
            coord := _cute_inactive_loop_block_coord(
                cg, block_id, source_node, length_hint
            )
        ) is not None:
            expr = coord
        elif (active_expr := active_iota_expr()) is not None:
            return active_expr
        elif (
            cute_iota_has_atomic_tensor_index_only_users(source_node, cg)
            and isinstance(start, int)
            and isinstance(step, int)
        ):
            return expr_from_string(
                "cute.make_identity_tensor({length})",
                length=ctx.to_ast(length_arg),
            )
        elif (
            synthetic := _cute_free_arange_axis_expr(
                cg, source_node, length_hint, start, step
            )
        ) is not None:
            return wrap(synthetic)
        else:
            raise exc.BackendUnsupported(
                "cute",
                f"hl.arange() axis block_id={block_id} is not active in this scope",
            )
    return wrap(expr, block_id)


@iota_lowering.register_codegen("cute")
def codegen_iota_cute(ctx: LoweringContext, node: Node) -> object:
    _refuse_size_derived_range(ctx, node.args[0])
    return _cute_iota_expr(
        ctx,
        source_node=node,
        length_arg=node.args[0],
        start=node.kwargs.get("start", 0),
        step=node.kwargs.get("step", 1),
        dtype_arg=node.kwargs.get("dtype"),
    )


def _refuse_size_derived_range(ctx: LoweringContext, length: object) -> None:
    """Refuse a range whose length is computed from a reduction dim's size
    (``hl.arange(row.size(1) // 2)``) other than the size itself, unless the
    dim's block size gives it the value the dim's extent gives, with any other
    block size in it (``row.size(1) // row.size(0)``) from the config on both
    sides.  The range runs over the lanes of the dim registered for its
    shape, which keeps the length traced over the block size
    (``resolve_reduction_sizes``): half of 129 columns, in 64-column chunks,
    would run 32 lanes, not 64."""
    from ..generate_ast import GenerateAST
    from .cute_reshape import _resolve_tile_extent

    value = length.meta.get("val") if isinstance(length, Node) else length
    if not isinstance(value, torch.SymInt):
        return
    env = CompileEnvironment.current()
    expr = value.node.expr
    if env.get_block_id(expr) is not None:
        return
    reductions = [
        (symbol, env.block_sizes[block_id])
        for symbol in expr.free_symbols
        if (block_id := env.get_block_id(symbol)) is not None
        and env.block_sizes[block_id].reduction
    ]
    if not reductions:
        return
    extents = {
        symbol: _to_sympy(info.size)
        for symbol, info in reductions
        if isinstance(info.size, (int, torch.SymInt))
    }
    assert isinstance(ctx.cg, GenerateAST)
    config = ctx.cg.device_function.config
    traced = _resolve_tile_extent(value, env, config)
    extent = expr.xreplace(extents)
    assert isinstance(extent, sympy.Expr)
    if (
        traced is None
        or len(extents) < len(reductions)
        or _resolve_tile_extent(extent, env, config) != traced
    ):
        raise exc.BackendUnsupported(
            "cute", "a range whose length is computed from a reduction dim's size"
        )


@arange_default_lowering.register_codegen("cute")
def codegen_arange_default_cute(ctx: LoweringContext, node: Node) -> object:
    _refuse_size_derived_range(ctx, node.args[0])
    return _cute_iota_expr(
        ctx,
        source_node=node,
        length_arg=node.args[0],
        dtype_arg=node.kwargs.get("dtype"),
    )


def _sort_args(node: Node) -> tuple[int, bool]:
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", -1)
    descending = (
        node.args[2] if len(node.args) > 2 else node.kwargs.get("descending", False)
    )
    assert isinstance(dim, int), f"sort dim must be int, got {type(dim)}"
    assert isinstance(descending, bool), (
        f"sort descending must be bool, got {type(descending)}"
    )
    input_val = node.args[0]
    assert isinstance(input_val, Node)
    input_tensor = input_val.meta["val"]
    ndim = input_tensor.ndim
    if dim < 0:
        dim = ndim + dim
    assert dim == ndim - 1, (
        f"sort only supports sorting on last dimension, got dim={dim}"
    )
    return dim, descending


def _emit_cute_rank_sort(
    ctx: LoweringContext,
    node: Node,
    load: CuteSortableLoad,
    input_tensor: torch.Tensor,
    *,
    descending: bool,
    k: int | None = None,
) -> tuple[ast.AST, ast.AST]:
    from ..generate_ast import GenerateAST
    from ..inductor_lowering import CodegenState
    from .scan_ops import cute_rank_sort_lines
    from .scan_ops import cute_serial_axis
    from .topk_store_mask import every_lane_holds_a_top_1

    if not isinstance(ctx.cg, GenerateAST):
        raise exc.NotAllowedInHelperFunction
    env = CompileEnvironment.current()
    state = CodegenState(ctx.cg, fx_node=node, env=ctx.env)
    axis = cute_serial_axis(state, input_tensor, input_tensor.ndim - 1, "sort")
    # The lane's position along the sorted dim: the rank it selects, and for
    # topk the output column it writes (``cute_topk_lane_expr``; None if every
    # lane selects the one element of a top-1).
    node.meta["cute_sort_axis"] = axis
    in_every_lane = k == 1 and every_lane_holds_a_top_1(node, ctx.cg)
    if k is not None:
        node.meta["cute_topk_lane_expr"] = None if in_every_lane else axis.position
        node.meta["cute_topk_k"] = k
    out_pos = ctx.cg.device_function.new_var("sort_out_pos")
    index_dtype = env.index_type()
    rank = "0" if in_every_lane else axis.position
    ctx.cg.add_statement(statement_from_string(f"{out_pos} = {index_dtype}({rank})"))
    statements, sorted_vals, sorted_indices = cute_rank_sort_lines(
        state,
        load,
        axis,
        descending,
        out_pos,
        k=k,
    )
    for statement in statements:
        ctx.cg.add_statement(statement_from_string(statement))
    return expr_from_string(sorted_vals), expr_from_string(sorted_indices)


@sort_lowering.register_codegen("cute")
def codegen_sort_cute(ctx: LoweringContext, node: Node) -> object:
    _, descending = _sort_args(node)
    input_node = node.args[0]
    assert isinstance(input_node, Node)
    input_tensor = input_node.meta["val"]
    load = _env_arg(ctx, input_node)
    if not isinstance(load, CuteSortableLoad):
        load = input_node.meta.get("cute_sortable_load")
    if not isinstance(load, CuteSortableLoad):
        raise exc.BackendUnsupported("cute", "torch.sort input")
    node.meta["cute_sort_load"] = load
    node.meta["cute_sort_descending"] = descending
    return _emit_cute_rank_sort(ctx, node, load, input_tensor, descending=descending)


@gather_lowering.register_codegen("cute")
def codegen_gather_cute(ctx: LoweringContext, node: Node) -> object:
    assert not node.kwargs, "gather does not support keyword arguments"
    assert len(node.args) == 3, f"gather expects 3 arguments, got {len(node.args)}"

    input_node = node.args[0]
    dim = node.args[1]
    index_node = node.args[2]
    assert isinstance(input_node, Node)
    assert isinstance(dim, int)
    assert isinstance(index_node, Node)

    from ...language.memory_ops import load
    from ..generate_ast import GenerateAST
    from ..host_function import HostFunction
    from ..inductor_lowering import CodegenState
    from ..tile_strategy import DeviceLoopState
    from ..tile_strategy import NDTileStrategy
    from ..variable_origin import GridOrigin
    from .cute_reshape import _resolve_tile_extent
    from .emitters.memory_access import _cute_active_index_var
    from .emitters.memory_access import _cute_combined_mask
    from .emitters.memory_access import _cute_remap_block_id
    from .emitters.memory_access import _cute_resolve_subscript

    if input_node.target is not load:
        from .warp_gather import can_gather_warp_registers

        if isinstance(ctx.cg, GenerateAST) and can_gather_warp_registers(ctx.cg, node):
            value = _env_arg(ctx, input_node)
            index = _env_arg(ctx, index_node)
            if isinstance(value, ast.expr) and isinstance(index, ast.expr):
                # A later launch pass can discard apparently unused axes.
                ctx.cg.device_function.cute_state.lanes.register_gather_x_warp = True
                # Converge the collective here, even when a later consumer
                # chooses its value under a per-lane predicate.
                return ctx.cg.lift(
                    expr_from_string(
                        "cute.arch.shuffle_sync({value}, cutlass.Int32({index}), mask=0xffffffff, mask_and_clamp=31)",
                        value=value,
                        index=index,
                    ),
                    prefix="warp_gather",
                )
        raise exc.BackendUnsupported("cute", "torch.gather input")
    unsupported = "torch.gather source must be an unmasked rectangular load; materialize the source and gather outside the kernel"
    tensor_node, indices, extra_mask, _ = input_node.args
    if (
        not isinstance(tensor_node, Node)
        or not isinstance(indices, (list, tuple))
        or (extra_mask is not None and extra_mask is not True)
    ):
        raise exc.BackendUnsupported("cute", unsupported)
    tensor = tensor_node.meta["val"]
    if not isinstance(tensor, torch.Tensor):
        raise exc.BackendUnsupported("cute", unsupported)
    if not isinstance(ctx.cg, GenerateAST):
        raise exc.NotAllowedInHelperFunction
    from .loop_carries import prepare_gather_range
    from .order_gathers import gather_snapshot_writes

    for active in ctx.cg.active_device_loops.values():
        for loop in active:
            if isinstance(loop, DeviceLoopState):
                prepare_gather_range(loop, ctx.cg)
    env = CompileEnvironment.current()
    state = CodegenState(ctx.cg, fx_node=input_node, env=ctx.env)
    proxies = [idx.meta["val"] if isinstance(idx, Node) else idx for idx in indices]
    expressions: list[object] = [
        _env_arg(ctx, idx) if isinstance(idx, Node) else idx for idx in indices
    ]

    # Bare tiles and full slices contribute result axes; scalar indices select
    # planes. A direct identity iota selects a prefix starting at zero.
    axes: list[int] = []
    blocks: dict[int, int] = {}
    iota_length: str | None = None
    for pos, idx in enumerate(proxies):
        if type(idx) is int:
            continue
        if isinstance(idx, torch.SymInt):
            block = env.get_block_id(idx)
            origin = HostFunction.current().expr_to_origin.get(idx.node.expr)
            if origin is not None and type(origin.origin) is GridOrigin:
                continue  # hl.grid selects one plane, not a result axis.
            if (
                block is None
                or env.is_jagged_tile(block)
                or not env.known_equal(idx, env.block_sizes[block].var)
                or block in blocks.values()
            ):
                raise exc.BackendUnsupported("cute", unsupported)
            blocks[pos] = block
        elif isinstance(idx, torch.Tensor):
            iota = indices[pos]
            if not (
                isinstance(iota, Node)
                and iota.target is torch.ops.prims.iota.default
                and iota.kwargs.get("start") == 0
                and iota.kwargs.get("step") == 1
                and idx.dtype in (torch.int32, torch.int64)
            ):
                raise exc.BackendUnsupported("cute", unsupported)
            if idx.dtype == torch.int32:
                capacity = _resolve_tile_extent(
                    idx.shape[0], env, ctx.cg.device_function.config
                )
                if capacity is None or capacity - 1 > torch.iinfo(idx.dtype).max:
                    raise exc.BackendUnsupported("cute", unsupported)
            length = iota.args[0]
            if isinstance(length, Node):
                expr = _env_arg(ctx, length)
                if not isinstance(expr, ast.AST):
                    raise exc.BackendUnsupported("cute", unsupported)
                iota_length = ast.unparse(expr)
            elif type(length) is int:
                iota_length = str(length)
            else:
                raise exc.BackendUnsupported("cute", unsupported)
        elif not (isinstance(idx, slice) and idx == slice(None)):
            raise exc.BackendUnsupported("cute", unsupported)
        axes.append(pos)
    # Only replay a lone iota on a scalar-indexed plane. Multiple tensor
    # indexers can share an axis instead of denoting independent slices.
    if iota_length is not None and len(axes) != 1:
        raise exc.BackendUnsupported("cute", unsupported)
    if not -len(axes) <= dim < len(axes):
        raise exc.InvalidReductionDim(dim)
    pos = axes[dim]
    ids = _env_arg(ctx, index_node)
    assert isinstance(ids, ast.AST)
    index_name = ctx.cg.lift(ids, dce=True, prefix="gather_index").id
    aliases = gather_snapshot_writes(state, node)
    snapshot = aliases is not None
    # tile_begin_var and the mask can emit temporaries. A saved row
    # needs those definitions at the load too. Keep the index itself
    # here, after the stores that may supply it.
    statements = ctx.cg.statements_stack[-1]
    setup_start = len(statements)

    # A full source slice starts at zero. With a tiled index on this axis,
    # use its local lane; two full slices share the existing load coordinate.
    full_slice_lanes: dict[int, str] = {}
    for result_axis, axis in enumerate(axes):
        if axis == pos or axis in blocks:
            continue
        extent = index_node.meta["val"].shape[result_axis]
        if env.known_equal(input_node.meta["val"].shape[result_axis], extent):
            continue
        if env.known_equal(tensor.shape[axis], 1):
            full_slice_lanes[axis] = "0"
            continue
        bid = env.resolve_block_id(extent)
        if bid is None or not env.known_equal(env.block_sizes[bid].var, extent):
            raise exc.BackendUnsupported("cute", unsupported)
        lane = _cute_active_index_var(state, bid)
        if lane is None:
            raise exc.BackendUnsupported("cute", unsupported)
        begin = ctx.cg.tile_begin_var(_cute_remap_block_id(state, bid))
        full_slice_lanes[axis] = f"(({lane}) - ({begin}))"

    # The gather index is relative to the source tile. The original lane's
    # mask cannot guard the selected lane at the tail of a different tile.
    # Keep the other source dimensions' coordinates and automatic masks.
    local = ctx.cg.device_function.new_var("gather_pos") if snapshot else index_name
    selected = local
    terms = [f"({local}) >= 0"]
    if pos in blocks:
        block = _cute_remap_block_id(state, blocks[pos])
        loops = ctx.cg.active_device_loops.get(block)
        owner = loops[-1] if loops else ctx.cg.current_grid_state
        info = owner.block_id_to_info.get(block) if owner else None
        if info is None or info.unsigned_grid_end:
            raise exc.BackendUnsupported("cute", unsupported)
        end = info.end_var_name
        end_expr = (
            info.grid_end_expr if info.grid_end_expr is not None else info.end_expr
        )
        if end is None and end_expr is not None:
            end = state.device_function.literal_expr(end_expr)
        if end is None:
            raise exc.BackendUnsupported("cute", unsupported)
        begin = ctx.cg.tile_begin_var(block)
        coord = f"cutlass.Int64({begin}) + cutlass.Int64({local})"
        selected = (
            f"({coord})"
            if snapshot
            else ctx.cg.lift(
                expr_from_string(coord), dce=True, prefix="gather_coord"
            ).id
        )
        terms.append(
            f"({local}) < ({state.device_function.block_size_var(block) or '1'})"
        )

        def physical_bound(value: str) -> str:
            # A guarded ND loop compares signed Int32 bounds, even when
            # the saved tensor-index value carries the same bits as Uint32.
            if isinstance(owner, DeviceLoopState) and isinstance(
                owner.strategy, NDTileStrategy
            ):
                return f"cutlass.Int32({value})"
            return value

        wide_extent = ctx.cg.unsigned_tile_edge(block, extent=True)
        if wide_extent is not None:
            # A literal unsigned stop must not be compared as a signed CuTe
            # operand. Every lane of a tile with a negative signed origin fits.
            terms.append(f"(({begin}) < 0 or ({local}) < ({wide_extent}))")
        else:
            # A nonnegative local index cannot move backwards unless the
            # signed coordinate overflows. Test that and the exclusive stop
            # directly: Uint64 zero-extends narrower signed CuTe scalars.
            terms.extend(
                (
                    f"({selected}) >= ({begin})",
                    f"({selected}) < ({physical_bound(end)})",
                )
            )
        if info.mask_has_lower_bound:
            lower = info.begin_var_name
            if lower is None and info.begin_expr is not None:
                lower = state.device_function.literal_expr(info.begin_expr)
            if lower is None:
                raise exc.BackendUnsupported("cute", unsupported)
            terms.append(f"({selected}) >= ({physical_bound(lower)})")

    # Resolve the original load before replacing the gathered coordinate. Its
    # tile still owns its block; a neighbouring full slice cannot borrow it.
    resolution = _cute_resolve_subscript(
        state,
        proxies,
        expressions,
        tensor=tensor,
        inactive_slice_expr="None",
        inactive_singleton_slice_expr="0",
    )
    index_exprs = resolution.index_exprs
    for axis in axes:
        if axis == pos or axis in full_slice_lanes:
            proxies[axis] = 0  # The selected coordinates are guarded below.
        elif axis not in blocks:
            # Mask each full slice with the block that supplied its address.
            bid = resolution.dims[axis].block_id
            proxies[axis] = 0 if bid is None else env.block_sizes[bid].var
    for axis, coord in full_slice_lanes.items():
        index_exprs[axis] = coord
        size = state.device_function.tensor_size(tensor, axis).name
        terms.extend((f"({coord}) >= 0", f"({coord}) < ({size})"))
    if pos in blocks and env.known_equal(tensor.shape[pos], 1):
        index_exprs[pos] = "0"
    else:
        index_exprs[pos] = selected
        physical = state.device_function.tensor_size(tensor, pos).name
        if iota_length is not None and iota_length != physical:
            terms.append(f"({local}) < ({iota_length})")
        terms.extend((f"({selected}) >= 0", f"({selected}) < ({physical})"))
    other_mask = _cute_combined_mask(state, proxies, None, tensor=tensor)
    if other_mask is not None:
        terms.append(other_mask)
    mask_expr = " and ".join(f"({term})" for term in terms)
    tensor_name = ctx.cg.device_function.tensor_arg(tensor).name
    # The read of an unsigned tensor is a signed value, and of a packed fp4
    # tensor a signed byte (``dtypes.cute_unsigned_read``): cast back to the
    # tensor's type, it joins the unsigned zero of its masked lanes (the DSL
    # refuses a join of a signed and an unsigned value).  Signed, bool and
    # float reads are returned as they are.
    load_expr = cute_unsigned_read(
        f"{tensor_name}[{', '.join(index_exprs)}]", tensor.dtype
    )
    if tensor.dtype is torch.bool:
        load_expr = f"({load_expr} != cutlass.Uint8(0))"
    zero = env.backend.dtype_str(tensor.dtype)
    if snapshot:
        from .scan_ops import emit_row_copy
        from .scan_ops import row_copy_position

        # Evaluate the same guarded read for every possible *local*
        # coordinate before the write. A private copy lets a thread select
        # an element even when another warp owned it. The row-copy rules
        # lift this out of the selected axis's lanes and order the write.
        df = ctx.cg.device_function
        size = input_node.meta["val"].shape[dim]
        extent = _resolve_tile_extent(size, env, df.config)
        if extent == 1 and not full_slice_lanes:
            value = _env_arg(ctx, input_node)
            assert isinstance(value, ast.AST)
            return expr_from_string(
                f"({{value}} if {index_name} == 0 else {zero}(0))", value=value
            )
        length = str(extent) if extent is not None else df.literal_expr(size)
        row = df.new_var("gather_row", dce=False)
        body, ahead = cute_codegen_state(ctx.cg).gather_sites[input_node]
        at = row_copy_position(state, body, ahead)
        setup = statements[setup_start:]
        del statements[setup_start:]
        body[at:at] = setup
        assert aliases is not None
        emit_row_copy(
            state,
            body,
            at + len(setup),
            row,
            local,
            length,
            zero,
            f"{load_expr} if {mask_expr} else {zero}(0)",
            aliases,
        )
        load_expr = cute_unsigned_read(
            f"{row}[cutlass.Int32({index_name})]", tensor.dtype
        )
        mask_expr = f"{index_name} >= 0 and {index_name} < {length}"
    return expr_from_string(f"({load_expr} if {mask_expr} else {zero}(0))")


def _topk_args(node: Node) -> tuple[int, int, bool]:
    k = node.args[1]
    assert isinstance(k, int), f"topk k must be int, got {type(k)}"
    dim = node.args[2] if len(node.args) > 2 else node.kwargs.get("dim", -1)
    largest = node.args[3] if len(node.args) > 3 else node.kwargs.get("largest", True)
    assert isinstance(dim, int), f"topk dim must be int, got {type(dim)}"
    assert isinstance(largest, bool), f"topk largest must be bool, got {type(largest)}"
    input_val = node.args[0]
    assert isinstance(input_val, Node)
    input_tensor = input_val.meta["val"]
    ndim = input_tensor.ndim
    if dim < 0:
        dim = ndim + dim
    assert dim == ndim - 1, f"topk only supports the last dimension, got dim={dim}"
    return k, dim, largest


@topk_lowering.register_codegen("cute")
def codegen_topk_cute(ctx: LoweringContext, node: Node) -> object:
    from .selection.ordered_selection import topk_outputs_keep_sort_lanes

    cute_state = ctx.cg.device_function.cute_state
    if cute_state.tcgen05.matmul_fx_nodes:
        staged = cute_state.tcgen05_staged_epilogue(
            ctx.cg.device_function.codegen.codegen_graphs, node
        )
        if staged is not None and node in staged.owned_nodes:
            from .device_state import DEFERRED_TCGEN05_ROW_REDUCTION

            return (
                cast("ast.AST", DEFERRED_TCGEN05_ROW_REDUCTION),
                cast("ast.AST", DEFERRED_TCGEN05_ROW_REDUCTION),
            )
    k, _, largest = _topk_args(node)
    input_node = node.args[0]
    assert isinstance(input_node, Node)
    input_tensor = input_node.meta["val"]
    loaded = _env_arg(ctx, input_node)
    load = input_node.meta.get("cute_sortable_load")
    if not isinstance(load, CuteSortableLoad):
        raise exc.BackendUnsupported("cute", "torch.topk input")
    if not topk_outputs_keep_sort_lanes(node):
        raise exc.BackendUnsupported(
            "cute",
            "torch.topk output that feeds anything but a store: its "
            "elements are held on the lanes of the sorted input dim",
        )
    if k == 1 and CompileEnvironment.current().known_equal(input_tensor.shape[-1], 1):
        # A singleton keeps the value that its masked load gave and has index
        # zero. Its size-one axis has no block owner or sorting coordinates to
        # publish.
        return loaded, expr_from_string("cutlass.Int64(0)")
    return _emit_cute_rank_sort(ctx, node, load, input_tensor, descending=largest, k=k)


class NumericExtremumLowering(Lowering):
    """Lower numeric extrema that choose the non-NaN operand when available."""

    def codegen(self, ctx: LoweringContext, node: Node) -> ast.AST:
        backend = CompileEnvironment.current().backend
        dtype = node.meta["val"].dtype
        from .handler_ops import unsigned_word_numeric_expr

        def operand(source: object) -> ast.AST:
            assert isinstance(source, Node)
            value = _env_arg(ctx, source)
            assert isinstance(value, ast.AST)
            numeric = unsigned_word_numeric_expr(
                value, source.meta["val"].dtype, ctx.cg.device_function
            )
            return backend.cast_ast(numeric, dtype)

        left, right = map(operand, node.args)
        operation = "min" if node.target is torch.ops.aten.fmin.default else "max"
        if dtype == torch.bool:
            # No ``cute.math`` extremum: it orders one-bit values as signed ones.
            return expr_from_string(
                bool_extremum_expr(operation, "{left}", "{right}"),
                left=left,
                right=right,
            )
        if dtype == torch.float32:
            cg = cast("GenerateAST", ctx.cg)
            module = "helion.runtime.cute.register_tensor"
            name = "_cute_numeric_extremum"
            if not any(
                isinstance(statement, ast.ImportFrom)
                and statement.module == module
                and any(alias.name == name for alias in statement.names)
                for statement in cg.module_statements
            ):
                cg.module_statements.append(
                    ast.ImportFrom(module=module, names=[ast.alias(name=name)], level=0)
                )
            return expr_from_string(
                f"{name}({{left}}, {{right}}, minimum={operation == 'min'})",
                left=left,
                right=right,
            )
        return expr_from_string(
            f"cute.math.{operation}({{left}}, {{right}}, propagate_nan=False)",
            left=left,
            right=right,
        )
