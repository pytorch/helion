"""Triton-backend codegen for ops defined in ``helion.language._tracing_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "triton")``
registrations; ``_tracing_ops`` imports it at the bottom so registration keeps
the same eager timing as before.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch
from torch._inductor.codegen.simd import constant_repr
from torch._inductor.utils import triton_type

from ...language import _decorators
from ...language._tracing_ops import _mask_select
from ...language._tracing_ops import _mask_to
from ..ast_extension import expr_from_string
from ..compile_environment import CompileEnvironment
from ..indexing_strategy import LiveLength
from ..indexing_strategy import SubscriptIndexing
from ..indexing_strategy import broadcast_width
from ..indexing_strategy import index_axes
from ..indexing_strategy import lane_extent
from ..indexing_strategy import padding_lengths
from ..indexing_strategy import reduction_uses_tile
from ..indexing_strategy import scan_broadcasts
from ..indexing_strategy import selected_index_axes
from ..indexing_strategy import subscript_value_dims
from ..tensor_utils import logical_bounds

if TYPE_CHECKING:
    import ast
    from collections.abc import Collection
    from collections.abc import Sequence

    from ..aten_lowering import LoweringContext
    from ..device_function import DeviceFunction
    from ..helper_function import CodegenInterface
    from ..indexing_strategy import Padding
    from ..inductor_lowering import CodegenState


def tile_length_expr(state: CodegenState, block: int) -> str | None:
    """Live length when a block can have a shorter tail."""
    mask = state.codegen.mask_var(block)
    env = CompileEnvironment.current()
    if mask is None or env.is_jagged_tile(block):
        return None
    width = state.device_function.resolved_block_size(block)
    if isinstance(width, int) and width == 1:
        return None
    loop = state.codegen.active_device_loops[block][-1]
    if loop.block_id_to_info[block].end_var_name is not None:
        return state.device_function.tile_extent_expr(block)
    return f"tl.sum({mask}.to(tl.int32), 0)"


def broadcast_scan_inputs(
    ctx: LoweringContext, node: torch.fx.Node
) -> dict[torch.fx.Node, ast.AST]:
    """Align a fresh scan axis and a live tile before pointwise arithmetic."""
    from ...language.memory_ops import load
    from ..inductor_lowering import CodegenState

    fn = ctx.cg.device_function
    env = CompileEnvironment.current()
    result: dict[torch.fx.Node, ast.AST] = {}
    for axis, size in enumerate(node.meta["val"].shape):
        block = env.get_block_id(size)
        if (
            block is None
            or env.block_sizes[block].reduction
            or env.is_jagged_tile(block)
            or (mask := fn.codegen.mask_var(block)) is None
        ):
            continue
        for arg, dim, repeat, condition in scan_broadcasts(node, axis):
            shape = arg.meta["val"].shape
            if repeat:
                physical = fn.tile_strategy.physical_dim(shape, dim)
                length = tile_length_expr(CodegenState(fn.codegen, node), block)
                if length is None:
                    continue
                expr = (
                    f"tl.where({length} == 1, "
                    f"tl.gather({{v}}, tl.full({{v}}.shape, 0, tl.int32), axis={physical}), {{v}})"
                )
            else:
                # A direct load already supplies zero in inactive lanes.
                if arg.target is load:
                    continue
                expand = fn.tile_strategy.expand_str(shape, dim)
                expr = f"tl.where({mask}{expand}, {{v}}, tl.full([], 0, {{v}}.dtype))"
            if condition is not sympy.true:
                when = fn.sympy_expr(cast("sympy.Expr", condition))
                expr = f"tl.where({when}, {expr}, {{v}})"
            value = ctx.cg.lift(
                result.get(arg, cast("ast.AST", ctx.env[arg])), prefix="scan_operand"
            )
            result[arg] = expr_from_string(expr, v=value)
    return result


def broadcast_selected_singletons(
    cg: CodegenInterface,
    operand: torch.fx.Node,
    value: ast.AST,
    result: torch.fx.Node | None = None,
    *,
    lengths: Padding | None = None,
    widths: dict[int, int] | None = None,
) -> ast.AST:
    """Replicate lane zero when a selected singleton meets a wider operand.

    A fill already has the right value everywhere. A scan or masked
    load can have different words in the inactive lanes.
    """
    from ...language.creation_ops import full

    fill = operand.target in (full, torch.ops.aten.full.default)
    if fill and not widths:
        return value
    fn = cg.device_function
    env = CompileEnvironment.current()
    if lengths is None:
        lengths = padding_lengths(operand)
    for axis, length in enumerate(reversed(lengths or ()), 1):
        shape = operand.meta["val"].shape
        dim = len(shape) - axis
        if widths and dim in widths:
            # The index and its mask must span the same lanes even for
            # fills. Never read outside the smaller backing, including
            # on lanes the access will subsequently mask out.
            width = widths[dim]
            physical = fn.tile_strategy.physical_dim(shape, dim)
            dims = [
                str(width) if i == physical else f"{{v}}.shape[{i}]"
                for i in range(len(fn.tile_strategy.physical_dims(shape)))
            ]
            target_shape = f"[{', '.join(dims)}]"
            if fill:
                indices = f"tl.full({target_shape}, 0, tl.int32)"
            else:
                lanes = f"tl.arange(0, {width}) % {{v}}.shape[{physical}]"
                if (
                    isinstance(length, LiveLength)
                    and logical_bounds(env, length.expr).lower <= 1
                ):
                    lanes = f"tl.where({length.singleton_test(fn)}, 0, {lanes})"
                expand = fn.tile_strategy.expand_str(shape, dim)
                indices = f"tl.broadcast_to(({lanes}){expand}, {target_shape})"
            value = expr_from_string(
                f"tl.gather({{v}}, {indices}, axis={physical})",
                v=cg.lift(value, prefix="index_operand"),
            )
            continue
        if fill:
            continue
        if not isinstance(length, LiveLength) or length.width == 1:
            continue
        if result is not None:
            target = padding_lengths(result)
            if target and len(target) >= axis and target[-axis] == length:
                continue
        if logical_bounds(env, length.expr).lower > 1:
            continue
        physical = fn.tile_strategy.physical_dim(shape, dim)
        original = cg.lift(value, prefix="singleton_operand")
        value = expr_from_string(
            f"tl.where({length.singleton_test(fn)}, "
            f"tl.gather({{v}}, tl.full({{v}}.shape, 0, tl.int32), axis={physical}), {{v}})",
            v=original,
        )
    return value


def broadcast_singleton_tail(
    state: CodegenState, argument: int, value: ast.AST
) -> ast.AST:
    """A tile operand may become a singleton while the address stays wide.

    Broadcast its first element on that iteration only. A store through
    the tile itself still takes the usual destination mask.
    """
    node = state.fx_node
    env = CompileEnvironment.current()
    if node is None or env.codegen_name != "triton":
        return value
    operand = node.args[argument]
    index = node.args[1]
    if not isinstance(operand, torch.fx.Node) or not isinstance(index, (list, tuple)):
        return value
    fake = operand.meta.get("val")
    if not isinstance(fake, torch.Tensor) or not fake.ndim:
        return value
    if not any(
        isinstance(entry, torch.fx.Node)
        and isinstance(entry.meta.get("val"), torch.Tensor)
        for entry in index
    ):
        if env.logical_widths:
            value = broadcast_selected_singletons(state.codegen, operand, value)
        return value
    rank, positions = index_axes(index, node)
    if env.logical_widths and env.has_padded_factories:
        lengths = padding_lengths(operand) or (None,) * fake.ndim
        # Even a single index can have a wider backing than a fixed
        # value or predicate with the same logical length.
        varying = {i for i, n in enumerate(lengths) if isinstance(n, LiveLength)}
        varying.update(
            dest + fake.ndim - rank for dest in selected_index_axes(index, positions)
        )
        if varying:
            sizes = SubscriptIndexing.node_shape(node)
            widths = {}
            for dim in sorted(varying):
                axis = dim + len(sizes) - fake.ndim
                if dim < 0 or axis < 0:
                    continue
                dst = broadcast_width(fake.size(dim), sizes[axis], state.config)
                if dst is not None:
                    widths[dim] = dst
            value = broadcast_selected_singletons(
                state.codegen, operand, value, lengths=lengths, widths=widths
            )
    for position, axes in positions.items():
        entry = index[position]
        assert isinstance(entry, torch.fx.Node)
        for i, dest in enumerate(axes):
            if dest is None:
                # A lone one-element index contributes a unit dimension
                # even though no nontrivial axis sizes it in index_axes.
                if len(axes) != 1 or not env.known_equal(entry.meta["val"].size(0), 1):
                    continue
                made = subscript_value_dims(index)[position]
                if len(made) != 1 or any(
                    made[0] in other for other in positions.values()
                ):
                    continue
                dest = made[0]
            # The destination has a declared width, independent of this
            # tile. A tile-derived index must keep its own mask.
            size = entry.meta["val"].size(i)
            axis = dest + fake.ndim - rank
            if axis < 0 or (block := env.get_block_id(fake.size(axis))) is None:
                continue
            if env.block_sizes[block].reduction:
                continue
            extent = env.block_sizes[block].size
            singleton = isinstance(extent, (int, torch.SymInt)) and env.known_equal(
                extent, 1
            )
            destination = []
            if isinstance(size, int):
                if size < 1 or (size == 1 and not singleton):
                    continue
            elif (
                not isinstance(
                    lane_extent(entry, i, role="index", selections=destination), str
                )
                and not destination
            ):
                continue
            if (length := tile_length_expr(state, block)) is None:
                continue
            condition = f"({length} == 1)"
            # A shared block symbol alone is not proof of a live tile.
            selections = []
            if not isinstance(
                lane_extent(operand, axis, role="value", selections=selections),
                torch.SymInt,
            ):
                continue
            if destination:
                if set(destination).intersection(selections):
                    continue
                full = " & ".join(
                    f"({state.device_function.sympy_expr(flag.expr)} == 0)"
                    for flag in destination
                )
                condition += f" & ({full})"
            for flag in selections:
                condition += f" & ({state.device_function.sympy_expr(flag.expr)} != 0)"
            physical = state.tile_strategy.physical_dim(fake.shape, axis)
            if state.tile_strategy.physical_dims(fake.shape)[physical] != [axis]:
                continue
            original = state.codegen.lift(value, prefix="tail_operand")
            # A whole axis of length one can also be backed by a different
            # physical width than its destination. Keep only one lane then.
            if singleton and not selections and not destination:
                dims = state.tile_strategy.shape_dims(fake.shape)
                dims[physical] = "1"
                value = expr_from_string(
                    f"tl.gather({{v}}, tl.full([{', '.join(dims)}], 0, tl.int32), axis={physical})",
                    v=original,
                )
            else:
                value = expr_from_string(
                    f"tl.where({condition}, tl.gather({{v}}, tl.full({{v}}.shape, 0, tl.int32), axis={physical}), {{v}})",
                    v=original,
                )
    return value


def _tile_mask_expr(
    fn: DeviceFunction,
    sizes: Sequence[int | torch.SymInt],
    block_ids: Collection[int] | None = None,
    *,
    operand: str,
    source: torch.fx.Node | None = None,
) -> str | None:
    """The mask of the active tiles over the dims of ``sizes`` (of the
    canonical ``block_ids`` only, if given), broadcast to that shape, or None
    when no such dim has a masked tile."""
    mask_exprs: list[str] = []
    input_sizes = [*sizes]
    env = CompileEnvironment.current()
    for dim, size in enumerate(input_sizes):
        widened = (
            env.widened_block_ids.get(size._sympy_())
            if source is not None
            and env.widened_block_ids
            and isinstance(size, torch.SymInt)
            else None
        )
        index = widened if widened is not None else env.resolve_block_id(size)
        if (
            index is not None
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
            if widened is not None:
                # The tile's mask can be shorter than the common backing.
                (width,) = fn.tile_strategy.shape_dims([size])
                expr = f"(tl.arange(0, {width}) < {fn.tile_extent_expr(index)}){expand}"
            if source is not None and not env.block_sizes[index].reduction:
                lengths = padding_lengths(source) if env.logical_widths else None
                use = reduction_uses_tile(
                    source, dim, lengths[dim] if lengths else None
                )
                if use is False:
                    continue
                if use is not True:
                    condition = fn.sympy_expr(cast("sympy.Expr", use))
                    expr = f"({expr} | (~({condition})))"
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
    from ...language.reduce_ops import _reduce
    from ..inductor_lowering import ReductionLowering

    tensor = state.proxy_arg(0)
    assert isinstance(tensor, torch.Tensor)
    other = state.proxy_arg(1)
    assert isinstance(other, (int, float, bool))
    source = None
    if state.fx_node is not None and all(
        user.target is _reduce
        or isinstance(user.meta.get("lowering"), ReductionLowering)
        for user in state.fx_node.users
    ):
        source = state.fx_node.args[0]
        assert isinstance(source, torch.fx.Node)
    mask_expr = _tile_mask_expr(
        state.device_function, tensor.size(), operand="{expr}", source=source
    )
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
