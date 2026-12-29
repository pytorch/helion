"""Pallas one-hot gather/scatter planning and fallback lowering."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ..ast_extension import expr_from_string
from ..utils import indexed_dims
from . import codegen as pallas_codegen
from .plan_tiling import pattern_value_dims

if TYPE_CHECKING:
    from ...runtime.config import Config
    from ..inductor_lowering import CodegenState
    from .memory_access import MemoryAccess
    from .plan_tiling import IndexingPattern


def one_hot_access_supported(access: MemoryAccess) -> bool:
    """Whether one-hot lowering supports the access independent of tiling."""
    from .memory_access import MemoryAccessKind
    from .memory_access import memory_access_mask
    from .memory_access import tensor_index_positions

    positions = tensor_index_positions(access)
    if len(positions) != 1 or memory_access_mask(access) is not None:
        return False
    position = positions[0]
    dim = indexed_dims(access.tensor.ndim, access.subscript)[position]
    if access.kind is MemoryAccessKind.LOAD:
        return access.tensor.dtype.is_floating_point or (
            dim == 0 and access.tensor.dtype == torch.int32
        )
    if access.kind is not MemoryAccessKind.STORE:
        return False
    index = access.subscript[position]
    index_value = index.meta.get("val") if isinstance(index, torch.fx.Node) else None
    return (
        access.tensor.dtype.is_floating_point
        and dim == 0
        and isinstance(index_value, torch.Tensor)
        and index_value.ndim == 1
    )


# Fail early on oversized tables instead of a generic Mosaic OOM.
# Replace with real VMEM budget accounting once available.
_GATHER_VMEM_THRESHOLD_BYTES: int = 16 << 20  # 16 MiB


def one_hot_access_may_fit_vmem(
    node: torch.fx.Node,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    block_size_minimums: dict[int, int],
) -> bool:
    """Whether some tiling could keep a one-hot access below the VMEM guard.

    Unknown symbolic extents are left to per-config planning rather than
    rejecting the kernel structurally.
    """
    from .plan_tiling import minimum_resident_block_elements

    resident_elements = minimum_resident_block_elements(
        node,
        tensor,
        subscript,
        block_size_minimums,
    )
    return (
        resident_elements is None
        or resident_elements * tensor.dtype.itemsize <= _GATHER_VMEM_THRESHOLD_BYTES
    )


@dataclass(frozen=True)
class GatherPlan:
    # A None consumes no table dim. A scalar consumes a table dim but
    # removes it from the block contracted with the one-hot matrix.
    indirect_pos: int
    table_dim: int
    block_dim: int
    # Rank of the resident block ``table[<the other entries>]``, which keeps
    # the index tensor's dim whole: a scalar index takes its dim away.
    resident_ndim: int
    index_ndim: int
    emit_select: bool


@dataclass(frozen=True)
class ScatterPlan:
    indirect_pos: int


def build_gather_plan(
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    indirect_positions: list[int],
    patterns: list[IndexingPattern],
    config: Config,
    has_extra_mask: bool,
) -> GatherPlan:
    """Validate the gather site and return its plan. Runs during plan_tiling."""
    from .plan_tiling import resident_block_elements

    if has_extra_mask:
        raise NotImplementedError(
            "Pallas gather: extra_mask is not supported for tensor indices"
        )
    if len(indirect_positions) > 1:
        raise NotImplementedError(
            "Pallas gather: multiple indirect dims are not supported"
        )
    indirect_pos = indirect_positions[0]
    emit_select = not tensor.dtype.is_floating_point
    table_dim = indexed_dims(tensor.ndim, subscript)[indirect_pos]
    assert table_dim is not None
    if emit_select and table_dim != 0:
        raise NotImplementedError(
            "Pallas gather: integer table gather on non-zero dim is not yet supported"
        )
    if emit_select and tensor.dtype != torch.int32:
        raise NotImplementedError(
            f"Pallas gather: integer table gather only supports torch.int32, "
            f"got {tensor.dtype}"
        )
    scalar_entries = [
        position
        for position, pattern in enumerate(patterns)
        if pattern_value_dims(pattern) == 0
    ]
    elements = resident_block_elements(tensor, patterns, config)
    _check_resident_block_size(
        elements * tensor.dtype.itemsize if elements is not None else None
    )

    idx_element = subscript[indirect_pos]
    index_ndim = idx_element.meta["val"].ndim  # type: ignore[union-attr]

    return GatherPlan(
        indirect_pos=indirect_pos,
        table_dim=table_dim,
        block_dim=table_dim - sum(pos < indirect_pos for pos in scalar_entries),
        resident_ndim=tensor.ndim - len(scalar_entries),
        index_ndim=index_ndim,
        emit_select=emit_select,
    )


def _check_resident_block_size(table_bytes: int | None) -> None:
    from ...exc import InvalidConfig

    if table_bytes is None or table_bytes <= _GATHER_VMEM_THRESHOLD_BYTES:
        return
    raise InvalidConfig(
        f"Pallas gather: resident block is {table_bytes} bytes, exceeds "
        f"the {_GATHER_VMEM_THRESHOLD_BYTES} byte VMEM threshold. The "
        "current codegen requires the full gather axis in VMEM; reduce "
        "V, tile the broadcast dims, or use a half-precision dtype."
    )


def build_scatter_plan(
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    indirect_positions: list[int],
    has_extra_mask: bool,
) -> ScatterPlan:
    """Validate a Pallas scatter site and return its one-hot plan."""
    if not tensor.dtype.is_floating_point:
        raise NotImplementedError(
            f"Pallas scatter: only floating-point output dtypes are supported, "
            f"got {tensor.dtype}"
        )
    if has_extra_mask:
        raise NotImplementedError(
            "Pallas scatter: extra_mask is not supported for tensor indices"
        )
    if len(indirect_positions) > 1:
        raise NotImplementedError(
            "Pallas scatter: multiple indirect dims are not supported"
        )
    indirect_pos = indirect_positions[0]
    if indexed_dims(tensor.ndim, subscript)[indirect_pos] != 0:
        raise NotImplementedError("Pallas scatter: only indirect dim 0 is supported")
    idx_element = subscript[indirect_pos]
    index_ndim = idx_element.meta["val"].ndim  # type: ignore[union-attr]
    if index_ndim != 1:
        raise NotImplementedError(
            "Pallas scatter: only rank-1 tensor indices are supported"
        )
    return ScatterPlan(indirect_pos=indirect_pos)


def _project_float_bits(
    state: CodegenState,
    matrix: str,
    values: ast.AST,
    dimensions: str,
    dtype: torch.dtype,
    jnp_dtype: str,
) -> ast.AST:
    """Apply a matrix with at most one 1 per row, preserving every source bit.

    A direct dot spreads NaNs and infinities through zero products and loses
    negative zero. Instead transport disjoint bit fields as normal bfloat16
    values, which are finite and exactly representable at DEFAULT precision.
    A dot starting from positive zero leaves all-zero bits for an
    unselected row, even for a product of negative zero.

    Use same-width bitcasts to preserve the layout. In fp32 the bfloat16 bits
    occupy the upper half of the word. Three default-precision products replace
    one HIGHEST product, without building an [indices, rows, columns] tensor.
    """
    half = dtype in (torch.float16, torch.bfloat16)
    uint = "jnp.uint16" if half else "jnp.uint32"
    word = "jnp.bfloat16" if half else "jnp.float32"
    if dtype.itemsize < 2:
        # The previous fp8 projection widened to fp32 on the MXU.
        values = expr_from_string("{value}.astype(jnp.float32)", value=values)
    bits = state.codegen.lift(
        expr_from_string(
            f"jax.lax.bitcast_convert_type({{value}}, {uint})", value=values
        ),
        dce=True,
        prefix="bits",
    ).id
    # For 16-bit words split the exponent between two complementary
    # fields. Each has a fixed zero and one in the exponent, so no shifts
    # or widening are needed. For fp32 place 11 bits at a time in [16, 27).
    fields = (
        ((0x0FFF, 0x3000, 0), (0xF000, 0x0400, 0))
        if half
        else (
            (0x000007FF, 0x38000000, 16),
            (0x003FF800, 0x38000000, 5),
            (0xFFC00000, 0x38000000, -6),
        )
    )

    def shifted(expr: str, amount: int) -> str:
        if amount == 0:
            return expr
        op = "<<" if amount > 0 else ">>"
        return f"({expr} {op} {abs(amount)})"

    parts = []
    for mask, prefix, shift in fields:
        mask_expr = f"{uint}({mask})"
        payload = shifted(f"({bits} & {mask_expr})", shift)
        encoded = f"jax.lax.bitcast_convert_type({payload} | {prefix}, {word})"
        projected = state.codegen.lift(
            expr_from_string(
                f"jax.lax.dot_general({matrix}, {encoded}, {dimensions}, "
                "preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)"
                f".astype({word})"
            ),
            dce=True,
            prefix="projected",
        ).id
        decoded = f"jax.lax.bitcast_convert_type({projected}, {uint})"
        parts.append(f"({shifted(decoded, -shift)} & {mask_expr})")
    result = " | ".join(parts)
    result_dtype = jnp_dtype if half else word
    expr = f"jax.lax.bitcast_convert_type({result}, {result_dtype})"
    if result_dtype != jnp_dtype:
        expr += f".astype({jnp_dtype})"
    return expr_from_string(expr)


def _projection_sizes(
    state: CodegenState, tensor: torch.Tensor, name: str, dim: int
) -> tuple[str, str]:
    """Return the one-hot width and the extent for wrapping indices."""
    width = f"{name}.shape[{dim}]"
    # A direct tile on this same axis can require host padding for pl.ds,
    # even if the direct access is emitted later. Only the matrix uses the
    # padding. For a purely indirect axis the ref already has the right size.
    tilings = state.device_function.pallas_tensor_dim_tilings.get(id(tensor))
    if tilings and tilings[dim].block_ids:
        return width, pallas_codegen.scalar_extent(tensor, name, dim)
    return width, width


def emit_gather(
    state: CodegenState,
    plan: GatherPlan,
    name: str,
) -> ast.AST:
    """Gather the selected rows of the resident table block.

    An index element in ``[-V, 0)`` counts from the end of the table's dim;
    one outside ``[-V, V)`` selects no row and gathers 0.
    """
    ast_subscripts = state.ast_args[1]
    assert isinstance(ast_subscripts, list)
    ast_idx = ast_subscripts[plan.indirect_pos]
    assert isinstance(ast_idx, ast.AST)
    idx_name = state.codegen.lift(ast_idx, dce=False, prefix="index").id
    tensor = state.proxy_arg(0)
    subscript = state.proxy_arg(1)
    assert isinstance(tensor, torch.Tensor)
    assert isinstance(subscript, (list, tuple))

    parts, value_none_dims = pallas_codegen.index_parts(state, subscript, tensor)
    # The one-hot matrix selects only the indirect axis. Normalize any
    # scalar panel selectors before loading the resident table, as for a
    # direct load. Mosaic does not wrap negative ref indices.
    pallas_codegen.prepare_scalar_access(
        state, tensor, name, parts, list(subscript), masked=False
    )
    jnp_dtype = pallas_codegen.memory_dtype_str(state, tensor)
    base_index = ", ".join(parts)
    table_expr = f"{name}[{base_index}]"

    # An element of the index tensor below zero counts from the end of the
    # table's dim, as ``tensor[index]`` counts it.  ``jax.nn.one_hot`` has no
    # row for an element outside ``[0, V)``, so one outside ``[-V, V)``
    # selects no row.
    p = plan.block_dim
    size, extent = _projection_sizes(state, tensor, name, plan.table_dim)
    rows = _rows_of_index(state, plan.indirect_pos, idx_name, extent)

    none_positions = [
        position for position, index in enumerate(subscript) if index is None
    ]
    if plan.emit_select:
        mask_expr = f"jax.nn.one_hot({rows}, {size}, dtype={jnp_dtype})"
        for _ in range(plan.resident_ndim - 1):
            mask_expr = f"jnp.expand_dims({mask_expr}, axis=-1)"
        result = expr_from_string(
            f"jnp.sum({table_expr} * {mask_expr}, "
            f"axis=jnp.ndim({idx_name}[...])"
            f").astype({jnp_dtype})"
        )
    elif plan.resident_ndim == 1 and none_positions != value_none_dims:
        # Keep the vector selection path for these gathers. A maximum
        # preserves a selected -0.0, but reductions can lose a selected
        # NaN, so check for that separately. For a matrix use the bit
        # projection below, which also works on int16 views of FP16 refs
        # and avoids expanding the mask across columns.
        selected = state.codegen.lift(
            expr_from_string(f"jax.nn.one_hot({rows}, {size}, dtype=jnp.bool_)"),
            dce=True,
            prefix="selected",
        ).id
        nan_rows = state.codegen.lift(
            expr_from_string(f"jnp.isnan({table_expr})"), dce=True, prefix="nan_rows"
        ).id
        rows_axis = f"jnp.ndim({idx_name}[...])"
        result = expr_from_string(
            f"jnp.where(jnp.any({selected}, axis=-1), "
            f"jnp.where(jnp.any({selected} & {nan_rows}, axis={rows_axis}), "
            f"jnp.asarray(jnp.nan, dtype={jnp_dtype}), "
            f"jnp.max(jnp.where({selected} & ~{nan_rows}, {table_expr}, "
            f"jnp.asarray(-jnp.inf, dtype={jnp_dtype})), "
            f"axis={rows_axis})), "
            f"jnp.asarray(0, dtype={jnp_dtype}))"
        )
    else:
        oh_dtype = "jnp.bfloat16" if tensor.dtype.itemsize == 2 else "jnp.float32"
        matrix = state.codegen.lift(
            expr_from_string(f"jax.nn.one_hot({rows}, {size}, dtype={oh_dtype})"),
            dce=True,
            prefix="one_hot",
        ).id
        result = _project_float_bits(
            state,
            matrix,
            expr_from_string(table_expr),
            f"((({plan.index_ndim},), ({p},)), ((), ()))",
            tensor.dtype,
            jnp_dtype,
        )
    if p > 0:
        n = plan.index_ndim
        src = tuple(range(n, n + p))
        dst = tuple(range(p))
        result = expr_from_string(
            f"jnp.moveaxis({{result}}, {src}, {dst})", result=result
        )
    # After restoring table order, pad the same clamped tiles as an ordinary
    # load. The tile mask expects block widths and excludes the unit axes.
    result = pallas_codegen._padded_value_for_load(
        state, tensor, subscript, parts, result, ref_name=name
    )
    result = pallas_codegen.select_gathered_by_load_mask(
        state, subscript, tensor, result
    )
    # The unit axes stand at the value's dims, not at the positions of the
    # ``None`` entries in the subscript: the two differ behind an index
    # tensor of two or more dims and behind a scalar index.
    return pallas_codegen.with_unit_axes(result, value_none_dims)


def _rows_of_index(state: CodegenState, position: int, idx_name: str, size: str) -> str:
    """The rows that the index at ``position`` of the subscript names in a
    dim of ``size``.  An index tensor's element below zero counts from the
    end, as ``tensor[index]`` counts it.  A slice's range (``x[a:b]`` with a
    bound that the device code computes, which the device IR makes
    ``hl.arange(a, b)`` and marks with ``a`` and ``b``) names the rows of
    Python's slice: the bounds count from the end each on its own and are
    clipped to the dim, and the positions past the stop name no row (-1),
    so that a range that crosses zero, ``x[-1:0]``, is empty.  The range
    keeps its traced length ``b - a``: where Python's slice is shorter (a
    bound clipped, or a range that crosses zero), the positions past its
    stop load 0 and store nothing.  A store through the same positions and
    a sum over the slice's dim get Python's result; a reader that sees the
    positions past the stop does not: a store of the slice, or of a value
    computed from it, into other positions, and a max or a mean over the
    slice's dim (KNOWN_GAPS.md, pallas-slice-shorter-than-its-traced-range)."""
    index = f"{idx_name}[...]"
    assert state.fx_node is not None
    entries = state.fx_node.args[1]
    assert isinstance(entries, (list, tuple))
    entry = entries[position]
    bounds = entry.meta.get("slice_range") if isinstance(entry, torch.fx.Node) else None
    if bounds is None:
        expr = f"jnp.where({index} < 0, {index} + {size}, {index})"
    else:
        lo, hi = (
            str(bound) if isinstance(bound, int) else state.sympy_expr(bound._sympy_())
            for bound in bounds
        )
        start, stop = (
            f"jnp.clip(jnp.where(({b}) < 0, ({b}) + {size}, ({b})), 0, {size})"
            for b in (lo, hi)
        )
        rows = f"({index} - ({lo}) + {start})"
        expr = f"jnp.where({rows} < {stop}, {rows}, -1)"
    return state.codegen.lift(expr_from_string(expr), dce=True, prefix="row").id


def _scatter_rows(state: CodegenState, plan: ScatterPlan, size: str) -> str:
    """The target's rows that the store's lanes name (``_rows_of_index``).

    An element of the index tensor below zero counts from the end of the
    target's dim, as in ``emit_gather``; one outside ``[-V, V)``, and a
    position past a slice's stop, has no row in ``[0, V)`` and its value is
    dropped.
    """
    ast_subscripts = state.ast_args[1]
    assert isinstance(ast_subscripts, list)
    ast_idx = ast_subscripts[plan.indirect_pos]
    assert isinstance(ast_idx, ast.AST)
    idx_name = state.codegen.lift(ast_idx, dce=False, prefix="index").id
    return _rows_of_index(state, plan.indirect_pos, idx_name, size)


def _scatter_one_hot_name(
    state: CodegenState,
    plan: ScatterPlan,
    rows: str,
    size: str,
) -> str:
    # TODO(tcombes): investigate making the metadata into dtype,
    # currently hitting Mosaic issues with bf16 mask.
    one_hot = f"jax.nn.one_hot({rows}, {size}, dtype=jnp.float32)"
    # A lane that the index tensor's tile masks names no row.  Such a lane
    # (past the tile's range, or padding past the index tensor's end) holds
    # the index 0 and the value 0: left in, it stores that 0 into row 0, and
    # as a later lane it wins over an element that really stores there.
    index_tensor = _scatter_index_tensor(state, plan)
    lanes = pallas_codegen.index_tensor_mask_terms(
        state, index_tensor, [*index_tensor.size()], 0, "jnp.float32"
    )
    if not lanes:
        return one_hot
    return state.codegen.lift(
        expr_from_string(f"{one_hot} * jnp.expand_dims({'*'.join(lanes)}, axis=-1)"),
        dce=True,
        prefix="lane_rows",
    ).id


def _scatter_index_tensor(state: CodegenState, plan: ScatterPlan) -> torch.Tensor:
    subscript = state.proxy_arg(1)
    assert isinstance(subscript, (list, tuple))
    index_tensor = subscript[plan.indirect_pos]
    assert isinstance(index_tensor, torch.Tensor)
    return index_tensor


def emit_scatter_store(
    state: CodegenState,
    plan: ScatterPlan,
    name: str,
    base_index: str,
    value: ast.AST,
) -> ast.AST:
    """Emit one Pallas program's tensor-indexed store block.

    ``base_index`` is the target block with the indirect dimension replaced by
    ``:``. For ``target[idx, cols] = value`` this is ``target[:, cols]``.

    Keep only the last lane targeting each row. A lane masked by its tile
    or outside the target has no row, so it cannot displace a real writer.
    Transposing the filtered map gives the projection from lanes to rows.

    The final expression is ``where(mask, updates, old_target_block)`` so
    untouched rows keep their previous value. A staged target therefore
    needs an input transfer, even when the source kernel only stores.
    Duplicate handling is local to this Pallas program; duplicate writes from
    different programs have the same unspecified winner semantics as regular
    parallel stores in other backends.
    """

    tensor = state.proxy_arg(0)
    assert isinstance(tensor, torch.Tensor)
    size, extent = _projection_sizes(state, tensor, name, 0)
    rows = _scatter_rows(state, plan, extent)
    oh = state.codegen.lift(
        expr_from_string(_scatter_one_hot_name(state, plan, rows, size)),
        dce=True,
        prefix="scatter_rows",
    ).id
    m = f"jnp.shape({oh})[0]"
    is_lane_j_after_i = f"jnp.triu(jnp.ones(({m}, {m}), dtype=jnp.float32), k=1)"
    same_output_row = (
        f"jax.lax.dot_general({oh}, jnp.swapaxes({oh}, 0, 1), (((1,), (0,)), ((), ())))"
    )
    is_last_writer = f"(jnp.sum(({same_output_row}) * ({is_lane_j_after_i}), axis=1) == 0).astype(jnp.float32)"
    row_to_lane = state.codegen.lift(
        expr_from_string(
            f"jnp.swapaxes({oh} * jnp.expand_dims({is_last_writer}, axis=1), 0, 1)"
        ),
        dce=True,
        prefix="row_to_lane",
    ).id
    matrix = (
        f"{row_to_lane}.astype(jnp.bfloat16)"
        if tensor.dtype.itemsize == 2
        else row_to_lane
    )
    jnp_dtype = pallas_codegen.memory_dtype_str(state, tensor)
    lane_values = state.codegen.lift(
        expr_from_string(f"jnp.asarray({{value}}, dtype={jnp_dtype})", value=value),
        dce=True,
        prefix="lane_values",
    )
    updates = _project_float_bits(
        state,
        matrix,
        lane_values,
        "(((1,), (0,)), ((), ()))",
        tensor.dtype,
        jnp_dtype,
    )
    mask_expr = f"(jnp.sum({row_to_lane}, axis=1) > 0).reshape(({size},) + (1,) * ({lane_values.id}.ndim - 1))"
    return expr_from_string(
        f"jnp.where({mask_expr}, {{updates}}, {name}[{base_index}])",
        updates=updates,
    )
