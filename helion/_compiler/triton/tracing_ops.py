"""Triton-backend codegen for ops defined in ``helion.language._tracing_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "triton")``
registrations; ``_tracing_ops`` imports it at the bottom so registration keeps
the same eager timing as before.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch._inductor.codegen.simd import constant_repr
from torch._inductor.utils import triton_type

from ...language import _decorators
from ...language._tracing_ops import _mask_select
from ...language._tracing_ops import _mask_to
from ..ast_extension import expr_from_string
from ..compile_environment import CompileEnvironment

if TYPE_CHECKING:
    import ast
    from collections.abc import Collection
    from collections.abc import Sequence

    from ..device_function import DeviceFunction
    from ..inductor_lowering import CodegenState


def _tile_mask_expr(
    fn: DeviceFunction,
    sizes: Sequence[int | torch.SymInt],
    block_ids: Collection[int] | None = None,
    *,
    operand: str,
) -> str | None:
    """The mask of the active tiles over the dims of ``sizes`` (of the
    canonical ``block_ids`` only, if given), broadcast to that shape, or None
    when no such dim has a masked tile."""
    mask_exprs: list[str] = []
    input_sizes = [*sizes]
    env = CompileEnvironment.current()
    for dim, size in enumerate(input_sizes):
        if (
            (index := env.resolve_block_id(size)) is not None
            and (block_ids is None or env.canonical_block_id(index) in block_ids)
            and (mask_var := fn.codegen.mask_var(index)) is not None
        ):
            expand = fn.tile_strategy.expand_str(input_sizes, dim)
            if env.is_jagged_tile(index):
                # Along this dim: the value may have the tile's size at
                # another one as well.
                mask_shape = env.jagged_tile_mask_shapes[index]
                expand = fn.tile_strategy.jagged_tile_expand_str(
                    mask_shape, input_sizes, dim
                )

            expr = f"({mask_var}{expand})"
            if expr not in mask_exprs:
                mask_exprs.append(expr)
    if not mask_exprs:
        return None
    mask_expr = "&".join(mask_exprs)
    if len(mask_exprs) < len(input_sizes):
        # A literal extent can belong to a materialized stack whose physical
        # width was rounded up. Broadcast to the actual value being masked.
        if any(
            isinstance(size, int) and size > 0 and size.bit_count() != 1
            for size in input_sizes
        ):
            shape = f"{operand}.shape"
        else:
            shape = fn.tile_strategy.shape_str(input_sizes)
        mask_expr = f"tl.broadcast_to({mask_expr}, {shape})"
    return mask_expr


def _shift_to_nearest_even(value: int, shift: int) -> int:
    if shift <= 0:
        return value << -shift
    high, low = divmod(value, 1 << shift)
    halfway = 1 << (shift - 1)
    return high + int(low > halfway or (low == halfway and high % 2 == 1))


def _bfloat16_mask_bits(value: float | bool) -> int:
    """Round a Python scalar through fp32 to bf16 without host floating arithmetic."""
    if isinstance(value, float):
        if math.isnan(value):
            return 0x7FC0
        negative = math.copysign(1.0, value) < 0
    else:
        negative = value < 0
    sign = int(negative) << 15
    if isinstance(value, float) and math.isinf(value):
        return sign | 0x7F80
    numerator, denominator = value.as_integer_ratio()
    magnitude = abs(numerator)
    if not magnitude:
        return sign

    # The denominator is a power of two. Round to fp32's 24-bit significand,
    # retaining subnormals at a fixed exponent. A carry can produce infinity.
    fraction_bits = denominator.bit_length() - 1
    exponent = magnitude.bit_length() - 1 - fraction_bits
    if exponent > 127:
        return sign | 0x7F80
    exponent = max(exponent, -126)
    significand = _shift_to_nearest_even(magnitude, fraction_bits + exponent - 23)
    fp32 = ((exponent + 126) << 23) + significand
    # The formats share an exponent. Discard the low 16 fraction bits.
    return sign | _shift_to_nearest_even(fp32, 16)


def _typed_mask_literal(value: float | bool, dtype: torch.dtype) -> str:
    # Triton's integer tl.full requires an integer literal. Convert a floating
    # identity on the host: casting a large exact value through fp32 can round.
    if dtype is torch.uint8 and isinstance(value, int) and -255 <= value < 0:
        # torch.full accepts negative integer fills down to -255 for
        # uint8. tl.full needs their unsigned representation. A negative
        # floating-point fill does not have the same conversion.
        value += 256
    if dtype is torch.bfloat16:
        # Emit the rounded word so signed zero and subnormals survive even
        # when a custom launcher bypasses the interpreter's bf16 fixes.
        bits = _bfloat16_mask_bits(value)
        return f"tl.cast(tl.full([], {bits}, tl.uint16), tl.bfloat16, bitcast=True)"
    if (
        isinstance(value, float)
        and value == 0.0
        and math.copysign(1.0, value) < 0
        and dtype
        in (
            torch.float16,
            torch.float32,
            torch.float64,
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        )
    ):
        # tl.full([], -0.0, dtype) can materialize positive zero. Create the
        # sign bit as an integer before bitcasting to a signed-zero format.
        bits = dtype.itemsize * 8
        return f"tl.cast(tl.full([], {1 << (bits - 1)}, tl.uint{bits}), {triton_type(dtype)}, bitcast=True)"
    if (
        isinstance(value, float)
        and not dtype.is_floating_point
        and not dtype.is_complex
    ):
        if dtype is torch.bool:
            value = bool(value)
        elif math.isfinite(value):
            integer = int(value)
            bounds = torch.iinfo(dtype)
            if bounds.min <= integer <= bounds.max:
                value = integer
    return f"tl.full([], {constant_repr(value)}, {triton_type(dtype)})"


def _typed_mask_select(
    state: CodegenState,
    selection: str,
    operand: ast.AST,
    other: float | bool,
    dtype: torch.dtype,
) -> ast.AST:
    """Apply a backend mask with a scalar fill at the input's precision."""
    if (
        dtype is torch.bfloat16
        and CompileEnvironment.current().device.type == "xpu"
        and _bfloat16_mask_bits(other) == 0x8000
    ):
        # Intel's native compiler can merge a negative-zero floating fill
        # with the positive zero in a masked load. Select the sign bit as
        # an integer at the physical width; an fp32-held bf16 stays fp32.
        # A second padded axis can mask an already selected expression.
        # Bind it once before reading its type and using its value.
        operand = state.codegen.lift(operand, dce=True, prefix="mask_input")
        width = "{expr}.dtype.primitive_bitwidth"
        integer = f"(tl.uint16 if {width} == 16 else tl.uint32 if {width} == 32 else tl.uint64)"
        selected = selection.format(
            expr="{expr}",
            value=f"{{expr}}.to({integer}, bitcast=True)",
            other=f"tl.full([], 1 << ({width} - 1), {integer})",
        )
        selected += ".to({expr}.dtype, bitcast=True)"
    else:
        selected = selection.format(
            expr="{expr}", value="{expr}", other=_typed_mask_literal(other, dtype)
        )
    return expr_from_string(selected, expr=operand)


@_decorators.codegen(_mask_to, "triton")
def _(state: CodegenState) -> ast.AST:
    tensor = state.proxy_arg(0)
    assert isinstance(tensor, torch.Tensor)
    other = state.proxy_arg(1)
    assert isinstance(other, (int, float, bool))
    mask_expr = _tile_mask_expr(state.device_function, tensor.size(), operand="{expr}")
    if mask_expr is None:
        return state.ast_arg(0)
    selection = f"tl.where({mask_expr}, {{value}}, {{other}})"
    return _typed_mask_select(state, selection, state.ast_arg(0), other, tensor.dtype)


@_decorators.codegen(_mask_select, "triton")
def _(state: CodegenState) -> ast.AST:
    tensor = state.proxy_arg(0)
    assert isinstance(tensor, torch.Tensor)
    block_ids = state.proxy_arg(2)
    assert isinstance(block_ids, tuple)
    mask_expr = _tile_mask_expr(
        state.device_function, tensor.size(), block_ids, operand="{expr}"
    )
    if mask_expr is None:
        return state.ast_arg(0)
    other = state.proxy_arg(1)
    if isinstance(other, (int, float, bool)):
        selection = f"tl.where({mask_expr}, {{value}}, {{other}})"
        return _typed_mask_select(
            state, selection, state.ast_arg(0), other, tensor.dtype
        )
    return expr_from_string(
        f"tl.where({mask_expr}, {{expr}}, {{other}})",
        expr=state.ast_arg(0),
        other=state.ast_arg(1),
    )
