"""Pallas one-hot gather/scatter planning and fallback lowering."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ..ast_extension import expr_from_string
from ..indexing_strategy import SubscriptIndexing
from . import codegen as pallas_codegen
from .plan_tiling import pattern_value_dims

if TYPE_CHECKING:
    from collections.abc import Sequence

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
    if access.kind is MemoryAccessKind.LOAD:
        return access.tensor.dtype.is_floating_point or (
            position == 0 and access.tensor.dtype == torch.int32
        )
    if access.kind is not MemoryAccessKind.STORE:
        return False
    index = access.subscript[position]
    index_value = index.meta.get("val") if isinstance(index, torch.fx.Node) else None
    return (
        access.tensor.dtype.is_floating_point
        and position == 0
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
    # Position of the index tensor in the subscript.  The emitter takes it for
    # the table dim that the index tensor indexes and for that dim's axis in
    # the resident block, which holds while no other entry stands ahead of
    # it that is no dim of both: a scalar index is declined for a float table
    # in ``build_gather_plan`` (an int32 table has its index tensor first), a
    # ``None`` in ``plan_tiling.minimum_resident_block_elements``.
    indirect_pos: int
    jnp_dtype: str
    # Rank of the resident block ``table[<the other entries>]``, which keeps
    # the index tensor's dim whole: a scalar index takes its dim away.
    resident_ndim: int
    index_ndim: int
    emit_select: bool
    use_highest_precision: bool


@dataclass(frozen=True)
class ScatterPlan:
    indirect_pos: int
    jnp_dtype: str
    target_ndim: int
    index_ndim: int


def build_gather_plan(
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    indirect_positions: list[int],
    patterns: list[IndexingPattern],
    config: Config,
    has_extra_mask: bool,
) -> GatherPlan:
    """Validate the gather site and return its plan. Runs during plan_tiling."""
    from ..compile_environment import CompileEnvironment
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
    if emit_select and indirect_pos != 0:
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
    if not emit_select and any(position < indirect_pos for position in scalar_entries):
        # The dot product contracts axis ``indirect_pos`` of the resident
        # block, which has lost the dim of a scalar index ahead of the index
        # tensor: the wrong dim where the two extents are equal, an error in
        # ``dot_general`` otherwise.  The right axis is ``indirect_pos`` less
        # the scalar entries ahead, which this lowering does not take: the
        # form is declined.
        raise NotImplementedError(
            "Pallas gather: a scalar index ahead of the index tensor is not "
            "supported for a floating-point table"
        )

    elements = resident_block_elements(tensor, patterns, config)
    _check_resident_block_size(
        elements * tensor.dtype.itemsize if elements is not None else None
    )

    # MXU truncates fp32 to bf16 without HIGHEST. For bf16/fp16 the truncation is a no-op.
    use_highest = tensor.dtype not in (torch.bfloat16, torch.float16)

    jnp_dtype = CompileEnvironment.current().backend.dtype_str(tensor.dtype)
    idx_element = subscript[indirect_pos]
    index_ndim = idx_element.meta["val"].ndim  # type: ignore[union-attr]

    return GatherPlan(
        indirect_pos=indirect_pos,
        jnp_dtype=jnp_dtype,
        resident_ndim=tensor.ndim - len(scalar_entries),
        index_ndim=index_ndim,
        emit_select=emit_select,
        use_highest_precision=use_highest,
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
    from ..compile_environment import CompileEnvironment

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
    if indirect_pos != 0:
        raise NotImplementedError("Pallas scatter: only indirect dim 0 is supported")
    if any(index is None for index in subscript):
        # ``emit_scatter_store`` projects the value of the subscript's shape
        # onto the rows of a block that has no axis for a ``None``.
        raise NotImplementedError(
            "Pallas scatter: a new axis (None) in the subscript is not supported"
        )
    idx_element = subscript[indirect_pos]
    index_ndim = idx_element.meta["val"].ndim  # type: ignore[union-attr]
    if index_ndim != 1:
        raise NotImplementedError(
            "Pallas scatter: only rank-1 tensor indices are supported"
        )
    jnp_dtype = CompileEnvironment.current().backend.dtype_str(tensor.dtype)
    return ScatterPlan(
        indirect_pos=indirect_pos,
        jnp_dtype=jnp_dtype,
        target_ndim=tensor.ndim,
        index_ndim=index_ndim,
    )


def emit_gather(
    state: CodegenState,
    plan: GatherPlan,
    name: str,
) -> ast.AST:
    """Emit ``one_hot(idx, V) @ table``.

    MXU accumulates in fp32 via ``preferred_element_type``. fp32 tables need
    HIGHEST and fp32 one_hot; bf16/fp16 stay in the table dtype (MXU truncation
    is a no-op and we avoid a VMEM upcast).

    Contracting dim is ``jnp.ndim(idx)``: one_hot adds one trailing axis.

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
    base_index = ", ".join(parts)
    table_expr = f"{name}[{base_index}]"

    # An element of the index tensor below zero counts from the end of the
    # table's dim, as ``tensor[index]`` counts it.  ``jax.nn.one_hot`` has no
    # row for an element outside ``[0, V)``, so one outside ``[-V, V)``
    # selects no row.
    p = plan.indirect_pos
    index = f"{idx_name}[...]"
    rows = state.codegen.lift(
        expr_from_string(
            f"jnp.where({index} < 0, {index} + {name}.shape[{p}], {index})"
        ),
        dce=True,
        prefix="row",
    ).id

    if plan.emit_select:
        mask_expr = f"jax.nn.one_hot({rows}, {name}.shape[{p}], dtype={plan.jnp_dtype})"
        for _ in range(plan.resident_ndim - 1):
            mask_expr = f"jnp.expand_dims({mask_expr}, axis=-1)"
        result = expr_from_string(
            f"jnp.sum({table_expr} * {mask_expr}, "
            f"axis=jnp.ndim({idx_name}[...])"
            f").astype({plan.jnp_dtype})"
        )
        result = pallas_codegen.select_gathered_by_load_mask(
            state, subscript, tensor, result
        )
        return pallas_codegen.with_unit_axes(result, value_none_dims)

    if plan.use_highest_precision:
        oh_dtype = "jnp.float32"
        table_dot_expr = f"{table_expr}.astype(jnp.float32)"
        precision_arg = "precision=jax.lax.Precision.HIGHEST, "
    else:
        oh_dtype = plan.jnp_dtype
        table_dot_expr = table_expr
        precision_arg = ""

    none_positions = [
        position for position, index in enumerate(subscript) if index is None
    ]
    if none_positions != value_none_dims:
        # A ``None`` whose unit axis stands at another dim of the value than
        # its position in the subscript: behind an index tensor of two or
        # more dims, or behind a scalar index.  The row is selected by the
        # one-hot mask, not multiplied by it: a product spreads a NaN or an
        # infinity of the table to the rows that do not select it
        # (``0 * nan``).  An index selects one row at most, so the maximum
        # over the rows with every other row at ``-inf`` is that row's
        # element as it is, a ``-0.0`` included (a sum would start from
        # ``0.0`` and lose the sign).  A selected NaN is not left to the
        # maximum, which runs over the elements that are not NaN: the mask
        # names it.  What a reduction by maximum makes of a NaN depends on
        # the JAX build (the CPU reduction of jaxlib 0.12.0.1 loses it
        # from 4,096 input elements on).  An index outside ``[-V, V)``
        # selects no row and gives 0, as the product does.  Same layout as
        # the product's: the index tensor's dims, then the block's other
        # dims.
        selected = state.codegen.lift(
            expr_from_string(
                f"jax.nn.one_hot({rows}, {name}.shape[{p}], dtype=jnp.bool_)"
            ),
            dce=True,
            prefix="selected",
        ).id
        mask_expr = selected
        any_expr = f"jnp.any({selected}, axis=-1)"
        for _ in range(plan.resident_ndim - 1):
            mask_expr = f"jnp.expand_dims({mask_expr}, axis=-1)"
            any_expr = f"jnp.expand_dims({any_expr}, axis=-1)"
        rows_expr = table_expr if p == 0 else f"jnp.moveaxis({table_expr}, {p}, 0)"
        nan_rows = state.codegen.lift(
            expr_from_string(f"jnp.isnan({rows_expr})"), dce=True, prefix="nan_rows"
        ).id
        rows_axis = f"jnp.ndim({idx_name}[...])"
        result = expr_from_string(
            f"jnp.where({any_expr}, "
            f"jnp.where(jnp.any({mask_expr} & {nan_rows}, axis={rows_axis}), "
            f"jnp.asarray(jnp.nan, dtype={plan.jnp_dtype}), "
            f"jnp.max(jnp.where({mask_expr} & ~{nan_rows}, {rows_expr}, "
            f"jnp.asarray(-jnp.inf, dtype={plan.jnp_dtype})), "
            f"axis={rows_axis})), "
            f"jnp.asarray(0, dtype={plan.jnp_dtype}))"
        )
    else:
        result = expr_from_string(
            "jax.lax.dot_general("
            f"jax.nn.one_hot({rows}, {name}.shape[{p}], dtype={oh_dtype}), "
            f"{table_dot_expr}, "
            f"(((jnp.ndim({idx_name}[...]),), ({p},)), ((), ())), "
            "preferred_element_type=jnp.float32, "
            f"{precision_arg}"
            f").astype({plan.jnp_dtype})"
        )
    if p > 0:
        n = plan.index_ndim
        src = tuple(range(n, n + p))
        dst = tuple(range(p))
        result = expr_from_string(
            f"jnp.moveaxis({{result}}, {src}, {dst})", result=result
        )
    # The tiles' mask, ahead of the unit axes: it is laid out for the value's
    # other dims.
    result = pallas_codegen.select_gathered_by_load_mask(
        state, subscript, tensor, result
    )
    # The unit axes stand at the value's dims, not at the positions of the
    # ``None`` entries in the subscript: the two differ behind an index
    # tensor of two or more dims and behind a scalar index.
    return pallas_codegen.with_unit_axes(result, value_none_dims)


def _scatter_one_hot_name(
    state: CodegenState,
    plan: ScatterPlan,
    name: str,
) -> str:
    ast_subscripts = state.ast_args[1]
    assert isinstance(ast_subscripts, list)
    ast_idx = ast_subscripts[plan.indirect_pos]
    assert isinstance(ast_idx, ast.AST)
    idx_name = state.codegen.lift(ast_idx, dce=False, prefix="index").id
    # An element of the index tensor below zero counts from the end of the
    # target's dim, as in ``emit_gather``; one outside ``[-V, V)`` has no
    # row and its value is dropped.
    index = f"{idx_name}[...]"
    size = f"{name}.shape[{plan.indirect_pos}]"
    rows = state.codegen.lift(
        expr_from_string(f"jnp.where({index} < 0, {index} + {size}, {index})"),
        dce=True,
        prefix="row",
    ).id
    # TODO(tcombes): investigate making the metadata into dtype,
    # currently hitting Mosaic issues with bf16 mask.
    one_hot = f"jax.nn.one_hot({rows}, {size}, dtype=jnp.float32)"
    # A lane that the index tensor's tile masks names no row.  Such a lane
    # (past the tile's range, or padding past the index tensor's end) holds
    # the index 0 and the value 0: left in, it stores that 0 into row 0, and
    # as a later lane it wins over an element that really stores there.
    index_tensor = _scatter_index_tensor(state, plan)
    lanes = _scatter_lane_terms(state, plan, [*index_tensor.size()], 0)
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


def _scatter_lane_terms(
    state: CodegenState,
    plan: ScatterPlan,
    sizes: Sequence[int | torch.SymInt],
    first_dim: int,
) -> list[str]:
    """The masks of the index tensor's tiles, each laid out for its dim of a
    value of ``sizes`` whose dims from ``first_dim`` on are the index
    tensor's: the lanes of the store that name no row.

    None where an active inner loop stages the target through a scratch or
    a pipeline buffer.  The store keeps the block's content in the rows that
    no lane names, and nothing fills such a scratch or buffer (KNOWN_GAPS.md,
    pallas-index-tensor-store-in-an-inner-loop-loses-unnamed-rows): there a
    row that only a masked lane names would go from that lane's 0 to the
    scratch's content.
    """
    tensor = state.proxy_arg(0)
    assert isinstance(tensor, torch.Tensor)
    if pallas_codegen.staged_by_an_active_loop(state, tensor):
        return []
    return pallas_codegen.index_tensor_mask_terms(
        state, _scatter_index_tensor(state, plan), sizes, first_dim, "jnp.float32"
    )


def _scatter_value_of_its_lanes(
    state: CodegenState, plan: ScatterPlan, value: ast.AST
) -> ast.AST:
    """``value`` with 0 in the lanes that the index tensor's tile masks.

    The one-hot gives such a lane no row, and the projections still multiply
    its value by that 0.  The value is what the statement computes from the
    0 of a padded load, which need not be finite (``1.0 / values[tile]``),
    and ``0 * inf`` is NaN in every row of the block: a select takes it out.
    """
    tensor = state.proxy_arg(0)
    subscript = state.proxy_arg(1)
    assert isinstance(tensor, torch.Tensor)
    assert isinstance(subscript, (list, tuple))
    lanes = _scatter_lane_terms(
        state,
        plan,
        SubscriptIndexing.compute_shape(tensor, [*subscript]),
        plan.indirect_pos,
    )
    if not lanes:
        return value
    return state.codegen.lift(
        pallas_codegen.select_by_mask(value, "*".join(lanes), tensor.dtype),
        dce=True,
        prefix="lane_values",
    )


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

    The lowering builds:
      - ``oh``: one-hot source-lane-to-target-row map, shape ``[M, V]``.  A
        lane that the index tensor's tile masks has no row, and its value
        is 0, where no inner loop stages the target
        (``_scatter_lane_terms``).
      - ``same_output_row``/``is_lane_j_after_i``/``is_last_writer``: local duplicate
        detection. If two lanes in this program target the same row, only the
        last source lane is kept.
      - ``row_to_lane``: target-row-to-source-lane map, shape ``[V, M]``.
      - ``updates``: projected values for every row in ``base_index``.
      - ``mask``: rows touched by this program.

    The final expression is ``where(mask, updates, old_target_block)`` so
    untouched rows keep their previous value.  It reads the block that it
    stores into: where an inner loop stages the target, that block is a
    scratch or a buffer that nothing filled (KNOWN_GAPS.md,
    pallas-index-tensor-store-in-an-inner-loop-loses-unnamed-rows).
    Duplicate handling is local to this Pallas program; duplicate writes from
    different programs have the same unspecified winner semantics as regular
    parallel stores in other backends.
    """

    value = _scatter_value_of_its_lanes(state, plan, value)
    oh = _scatter_one_hot_name(state, plan, name)
    m = f"jnp.shape({oh})[0]"
    eye = f"jnp.eye({m}, dtype=jnp.float32)"
    is_lane_j_after_i = f"jnp.triu(jnp.ones(({m}, {m}), dtype=jnp.float32), k=1)"
    same_output_row = (
        f"jax.lax.dot_general({oh}, jnp.swapaxes({oh}, 0, 1), (((1,), (0,)), ((), ())))"
    )
    is_last_writer = f"(jnp.sum(({same_output_row}) * ({is_lane_j_after_i}), axis=1) == 0).astype(jnp.float32)"
    row_to_lane = (
        f"jax.lax.dot_general(jnp.swapaxes({oh}, 0, 1), "
        f"({eye}) * jnp.expand_dims({is_last_writer}, axis=0), "
        "(((1,), (0,)), ((), ())))"
    )
    updates = expr_from_string(
        "jax.lax.dot_general("
        f"{row_to_lane}, "
        "{value}.astype(jnp.float32), "
        "(((1,), (0,)), "
        "((), ())), "
        "preferred_element_type=jnp.float32, "
        "precision=jax.lax.Precision.HIGHEST"
        f").astype({plan.jnp_dtype})",
        value=value,
    )
    mask_expr = (
        "jax.lax.dot_general("
        f"{row_to_lane}, "
        "jnp.ones_like({value}, dtype=jnp.float32), "
        "(((1,), (0,)), ((), ()))"
        ") > 0"
    )
    return expr_from_string(
        f"jnp.where({mask_expr}, {{updates}}, {name}[{base_index}])",
        updates=updates,
        value=value,
    )
