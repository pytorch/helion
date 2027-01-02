"""Run-time extents of slices represented by fixed-size gather vectors."""

from __future__ import annotations

import ast
from itertools import starmap
from typing import TYPE_CHECKING

import torch
from torch._inductor.codegen.simd import constant_repr
from torch._inductor.ir import Reduction

from ...language._tracing_ops import _mask_to
from ...language._tracing_ops import _new_var
from ...language.memory_ops import store
from ..ast_extension import expr_from_string
from ..compile_environment import CompileEnvironment
from ..inductor_lowering import PointwiseLowering
from ..inductor_lowering import ReductionLowering

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..helper_function import CodegenInterface
    from ..inductor_lowering import GraphInterpreter

SLICE_LENGTHS = "pallas_slice_lengths"
_REDUCED_LENGTH = "pallas_slice_reduced_length"
_SINGLETON_IDENTITIES = {
    torch.ops.aten.sum.default: "0",
    torch.ops.aten.sum.dim_IntList: "0",
    torch.ops.aten.mean.default: "jnp.nan",
    torch.ops.aten.mean.dim: "jnp.nan",
    torch.ops.aten.prod.default: "1",
    torch.ops.aten.prod.dim_int: "1",
}


def reset_slice_lengths(node: torch.fx.Node) -> None:
    # The same FX nodes can be lowered under different transfer plans.
    node.meta.pop(SLICE_LENGTHS, None)
    node.meta.pop(_REDUCED_LENGTH, None)


def slice_bound_expr(bound: str, size: str, *, physical_start: bool = False) -> str:
    """A Python slice endpoint, also usable inside a DMA index map."""
    relative = f"jnp.where(({bound}) < 0, ({bound}) + {size}, ({bound}))"
    # A logical endpoint can equal size. A fixed transfer has only
    # width - 1 rows of extra padding, even for an empty logical slice.
    upper = size
    if physical_start:
        upper = f"{size} - 1" if size.isdigit() and int(size) else f"max(0, {size} - 1)"
    return f"jnp.minimum(jnp.maximum({relative}, 0), {upper})"


def slice_bounds(cg: CodegenInterface, lo: str, hi: str, size: str) -> tuple[str, str]:
    """Normalize both ends of a unit-step Python slice independently."""
    start, stop = (
        cg.lift(
            expr_from_string(slice_bound_expr(b, size)),
            dce=True,
            prefix="slice_bound",
        ).id
        for b in (lo, hi)
    )
    return start, stop


def record_slice_length(
    cg: CodegenInterface, node: torch.fx.Node, axis: int, start: str, stop: str
) -> str:
    count = cg.lift(
        expr_from_string(f"jnp.maximum(0, {stop} - {start})"),
        dce=True,
        prefix="slice_length",
    ).id
    node.meta.setdefault(SLICE_LENGTHS, {})[axis] = count
    return count


def _broadcast_singletons(source: torch.fx.Node, value: object) -> ast.AST:
    """Expand a clipped singleton where a consumer broadcasts it.

    Keep absent rows zero in the gather itself. A reduction, for
    example, must count a singleton exactly once.
    """
    assert isinstance(value, ast.AST)
    result = value
    for axis, length in source.meta[SLICE_LENGTHS].items():
        first = ", ".join([":"] * axis + [":1"])
        result = expr_from_string(
            f"jnp.where({length} == 1, {{value}}[{first}], {{value}})",
            value=result,
        )
    return result


def _reshape_slice(
    cg: CodegenInterface, node: torch.fx.Node, source: torch.fx.Node, value: object
) -> dict[torch.fx.Node, ast.AST]:
    """Move padding to the inferred dimension of a view.

    A view of a clipped leading dimension only needs a new live count.
    Flattening a clipped column, though, must skip the missing columns
    in every row. Map the logical flat index back to the padded input.
    """
    assert isinstance(value, ast.AST)
    shape = node.args[1]
    assert isinstance(shape, (tuple, list))
    strategy = cg.device_function.tile_strategy
    before = strategy.shape_dims(source.meta["val"].shape)
    after = strategy.shape_dims(node.meta["val"].shape)
    lengths = source.meta[SLICE_LENGTHS]
    if -1 in shape:
        dim = shape.index(-1)
    elif "inferred_reshape_dim" in node.meta:
        dim = node.meta["inferred_reshape_dim"]
    elif len(after) == 1:
        # reshape(-1) of a non-contiguous source decomposes to clone
        # and view([traced_numel]), with the -1 already resolved.
        dim = 0
    elif before == after:
        node.meta[SLICE_LENGTHS] = lengths
        return {}
    else:
        return {}
    logical = list(starmap(lengths.get, enumerate(before)))

    def product(sizes: list[str]) -> str:
        return " * ".join(f"({s})" for s in sizes) or "1"

    if len(lengths) == 1:
        axis, count = next(iter(lengths.items()))
        if before[:axis] == after[:dim] and before[axis] == after[dim]:
            node.meta[SLICE_LENGTHS] = {dim: count}
            return {}
    count = cg.lift(
        expr_from_string(
            f"({product(logical)}) // ({product(after[:dim] + after[dim + 1 :])})"
        ),
        dce=True,
        prefix="slice_length",
    ).id
    node.meta[SLICE_LENGTHS] = {dim: count}
    if len(lengths) == 1 and all(
        s == "1" for s in before[: min(lengths)] + after[:dim]
    ):
        return {}

    # Every split of the flattened index inserts the padding skipped in
    # the previous, more minor dimension. Empty slices have no live
    # indices. Keep all divisor and gather operands valid for them too.
    index = cg.lift(
        expr_from_string(f"jnp.arange({product(after)}, dtype=jnp.int32)"),
        dce=True,
        prefix="slice_index",
    ).id
    if dim:
        outer = product(after[dim:])
        index = cg.lift(
            expr_from_string(
                f"({index} // ({outer})) * {count} * ({product(after[dim + 1 :])}) + {index} % ({outer})"
            ),
            dce=True,
            prefix="logical_index",
        ).id
    for axis in sorted(lengths, reverse=True):
        if axis == 0:
            break
        stride = product(before[axis + 1 :])
        width = cg.lift(
            expr_from_string(f"jnp.maximum(1, ({lengths[axis]}) * ({stride}))"),
            dce=True,
            prefix="live_width",
        ).id
        index = cg.lift(
            expr_from_string(
                f"({index} // {width}) * ({before[axis]}) * ({stride}) + {index} % {width}"
            ),
            dce=True,
            prefix="padded_index",
        ).id
    return {
        source: expr_from_string(
            f"jnp.take_along_axis(jnp.ravel({{value}}), jnp.minimum({index}, ({product(before)}) - 1), axis=0)",
            value=value,
        )
    }


def slice_operands(
    cg: CodegenInterface, node: torch.fx.Node, operands: Mapping[torch.fx.Node, object]
) -> dict[torch.fx.Node, ast.AST]:
    """Track logical shape through pointwise ops and exclude missing lanes
    from reductions. A fixed-width target can consume a singleton.
    """

    if node.target is store:
        source = node.args[2]
        if isinstance(source, torch.fx.Node) and SLICE_LENGTHS in source.meta:
            return {source: _broadcast_singletons(source, operands[source])}
        return {}
    output = node.meta.get("val")
    if not isinstance(output, torch.Tensor):
        return {}
    inputs = [
        arg
        for arg in node.all_input_nodes
        if isinstance(arg.meta.get("val"), torch.Tensor)
    ]
    if not any(SLICE_LENGTHS in arg.meta for arg in inputs):
        return {}
    lowering = node.meta.get("lowering")
    source = inputs[0]
    tensor = source.meta["val"]
    lengths = source.meta.get(SLICE_LENGTHS, {})
    aten = torch.ops.aten
    if lengths and node.target in (aten.view.default, aten.reshape.default):
        return _reshape_slice(cg, node, source, operands[source])
    if lengths and node.target is aten.permute.default:
        order = node.args[1]
        assert isinstance(order, (tuple, list))
        node.meta[SLICE_LENGTHS] = {
            i: lengths[axis % tensor.ndim]
            for i, axis in enumerate(order)
            if isinstance(axis, int) and axis % tensor.ndim in lengths
        }
        return {}
    if lengths and node.target in (aten.unsqueeze.default, aten.squeeze.dim):
        dim = node.args[1]
        assert isinstance(dim, int)
        dim %= max(output.ndim, tensor.ndim)
        shift = output.ndim - tensor.ndim
        node.meta[SLICE_LENGTHS] = {
            axis + shift if axis >= dim else axis: length
            for axis, length in lengths.items()
            if shift >= 0 or axis != dim
        }
        return {}
    if lengths and node.target is aten.expand.default:
        shape = node.args[1]
        assert isinstance(shape, (tuple, list))
        lead = output.ndim - tensor.ndim
        kept = {
            axis + lead: length
            for axis, length in lengths.items()
            if shape[axis + lead] == -1
        }
        if kept:
            node.meta[SLICE_LENGTHS] = kept
        if len(kept) < len(lengths):
            return {source: _broadcast_singletons(source, operands[source])}
        return {}

    def keep_unreduced_axes(dims: list[int]) -> None:
        removed = dims if output.ndim < tensor.ndim else []
        remaining = {
            axis - sum(dim < axis for dim in removed): count
            for axis, count in lengths.items()
            if axis not in dims
        }
        if remaining:
            node.meta[SLICE_LENGTHS] = remaining

    if isinstance(lowering, ReductionLowering):
        if len(inputs) != 1:
            return {}
        dims = lowering.reduced_dims(node, tensor)
        if len(dims) != 1:
            return {}
        dim = dims[0]
        keep_unreduced_axes(dims)
        if dim not in lengths:
            return {}
        node.meta[_REDUCED_LENGTH] = lengths[dim]
        val = operands[source]
        assert isinstance(val, ast.AST)
        identity = Reduction.default_accumulator(lowering.reduction_type, tensor.dtype)
        assert isinstance(identity, (int, float))
        dtype = CompileEnvironment.current().backend.dtype_str(tensor.dtype)
        return {
            source: expr_from_string(
                f"jnp.where(lax.broadcasted_iota(jnp.int32, {{value}}.shape, {dim}) < {lengths[dim]}, "
                f"{{value}}, jnp.asarray({constant_repr(identity)}, dtype={dtype}))",
                value=val,
            )
        }
    if not node.kwargs.get("_extra_args") and (
        node.target in _SINGLETON_IDENTITIES
        or (
            isinstance(lowering, PointwiseLowering)
            and isinstance(node.target, torch._ops.OpOverload)
            and tensor.ndim > output.ndim
        )
    ):
        # Inductor lowers a one-element reduction as pointwise. Its
        # surviving axes stay in order, even for a trailing reduction.
        dims = ReductionLowering._get_reduction_dims(node, tensor)
        keep_unreduced_axes(dims)
        # Python may have clipped even the one reduced element away.
        empty = [f"({length} == 0)" for dim, length in lengths.items() if dim in dims]
        if empty and node.target in _SINGLETON_IDENTITIES:
            val = operands[source]
            assert isinstance(val, ast.AST)
            return {
                source: expr_from_string(
                    f"jnp.where({' | '.join(empty)}, {_SINGLETON_IDENTITIES[node.target]}, {{value}})",
                    value=val,
                )
            }
        return {}
    if node.target in (torch.ops.aten.mean.dim, torch.ops.aten.mean.default):
        # The final pointwise division uses an already reduced sum.
        if SLICE_LENGTHS in inputs[0].meta:
            node.meta[SLICE_LENGTHS] = inputs[0].meta[SLICE_LENGTHS]
        return {}
    if node.target in (_mask_to, _new_var, aten.clone.default, aten._to_copy.default):
        source = inputs[0]
        if SLICE_LENGTHS in source.meta:
            node.meta[SLICE_LENGTHS] = source.meta[SLICE_LENGTHS]
        return {}
    if isinstance(lowering, PointwiseLowering):
        # Broadcasting aligns dimensions from the right. A fixed non-unit
        # operand consumes the broadcast singleton and fixes the result's
        # length. Two slices broadcast to the non-singleton length.
        result: dict[int, str] = {}
        fixed: set[int] = set()
        for source in inputs:
            tensor = source.meta["val"]
            for dim, size in enumerate(tensor.shape):
                axis = output.ndim - tensor.ndim + dim
                if axis < 0:
                    continue
                length = source.meta.get(SLICE_LENGTHS, {}).get(dim)
                if length is None:
                    if not isinstance(size, int) or size != 1:
                        fixed.add(axis)
                elif axis not in result:
                    result[axis] = length
                elif result[axis] != length:
                    result[axis] = f"jnp.where({length} == 1, {result[axis]}, {length})"
        for axis in fixed:
            result.pop(axis, None)
        if result:
            node.meta[SLICE_LENGTHS] = result
        if len(inputs) > 1:
            return {
                source: _broadcast_singletons(source, operands[source])
                for source in inputs
                if SLICE_LENGTHS in source.meta
            }
    return {}


def slice_mean(interp: GraphInterpreter, node: torch.fx.Node) -> object:
    """Divide Inductor's masked sum by the live count before rounding."""

    # The final mean node only reads its lowered sum. The original
    # input slot has already been removed by strip_unused_inputs.
    if not node.kwargs.get("_extra_args") or len(node.all_input_nodes) != 1:
        return NotImplemented
    (total,) = node.all_input_nodes
    if (length := total.meta.get(_REDUCED_LENGTH)) is None:
        return NotImplemented
    result = interp.env[total]
    assert isinstance(result, ast.AST)
    dtype = CompileEnvironment.current().backend.dtype_str(node.meta["val"].dtype)
    return expr_from_string(
        f"lax.convert_element_type({{total}} / {length}, {dtype})", total=result
    )
