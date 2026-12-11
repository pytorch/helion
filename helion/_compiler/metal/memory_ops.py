"""Metal-backend codegen for ops defined in ``helion.language.memory_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "metal")``
registrations; ``memory_ops`` imports it at the bottom so registration keeps
the same eager timing as before.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import torch

from ... import exc
from ...language import _decorators
from ...language.memory_ops import load
from ...language.memory_ops import store
from ...language.tile_ops import tile_index
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..indexing_strategy import SubscriptIndexing
from . import mpp_matmul
from .factored_dims import FactoredValue
from .factored_dims import factored_load
from .factored_dims import factored_store
from .lane_fold import INSIDE_SLICE_GLOBAL
from .lane_fold import load_mask_other
from .lane_fold import tl_load

if TYPE_CHECKING:
    from ..indexing_strategy import PerDimIndexing
    from ..inductor_lowering import CodegenState


def _position_lane_indices(
    state: CodegenState, tensor: torch.Tensor, subscript: list[object]
) -> tuple[dict[int, str], list[str]]:
    """Tensor dim -> index of each slice dim of an access that sits at a
    position lane of its block (``repeated_blocks``), empty for none, and
    the surplus-thread masks of the positions on a thread axis.

    Such an access is emitted here, not by ``PointerIndexingStrategy``, so
    the strategy's index for that dim can be replaced.  What it adds besides
    can't apply: the store's scalar-pointer reshape (a position dim keeps the
    offset block-shaped), FP8's float ``other`` (Metal has no FP8), and the
    eviction and contiguity hints (Metal's walker drops them).

    The shared mask still tests the block's thread index on a position dim.
    That only drops repeated work: a thread past the block's extent has every
    access to the block masked, and the threads within it cover every lane.
    """
    from .reduction_strategy import MetalPersistentReductionStrategy
    from .repeated_blocks import slice_output_dims
    from .repeated_blocks import slice_start_step

    env = CompileEnvironment.current()
    shape = SubscriptIndexing.compute_shape(tensor, subscript, state)

    def lane(out_dim: int) -> tuple[str, str | None] | None:
        block_id = env.get_block_id(shape[out_dim])
        if block_id is None:
            return None
        strategy = state.tile_strategy.block_id_to_strategy.get((block_id,))
        if not isinstance(strategy, MetalPersistentReductionStrategy):
            return None
        position = len(shape) - 1 - out_dim
        if (index := strategy.position_lane(position)) is None:
            return None
        return index, strategy.position_lane_mask(position)

    dims = slice_output_dims(subscript)
    if dims is None:
        if any(lane(out_dim) for out_dim in range(len(shape))):
            raise exc.BackendUnsupported(
                "metal",
                f"a tensor index beside a repeated `:` slice block: {subscript}",
            )
        return {}, []
    indices: dict[int, str] = {}
    masks: list[str] = []
    for out_dim, (tensor_dim, k) in dims.items():
        if (position_lane := lane(out_dim)) is not None:
            lane_var, mask = position_lane
            start, step = (
                state.device_function.literal_expr(v) for v in slice_start_step(k)
            )
            indices[tensor_dim] = f"({start} + ({lane_var}) * {step})"
            if mask is not None:
                masks.append(mask)
    return indices, masks


def _position_lane_offset(
    state: CodegenState,
    tensor: torch.Tensor,
    per_dim: PerDimIndexing,
    lanes: dict[int, str],
) -> ast.AST:
    """``SubscriptIndexing.create``'s offset, with the position lanes' indices."""
    env = CompileEnvironment.current()
    return expr_from_string(
        "+".join(
            f"{lanes.get(i, index)} * "
            f"{state.device_function.tensor_stride(tensor, i).name}"
            for i, index in enumerate(per_dim.dim_index_exprs)
            if lanes.get(i, index) != "0" and not env.known_equal(tensor.size(i), 1)
        )
    )


def _lane_mask(per_dim: PerDimIndexing, masks: list[str]) -> ast.AST:
    """The access's mask, and the surplus-thread masks of its hosted positions."""
    if not masks:
        return per_dim.mask_expr
    extra = " & ".join(masks)
    if not per_dim.has_mask():
        return expr_from_string(extra)
    return expr_from_string(f"{{mask}} & {extra}", mask=per_dim.mask_expr)


def _position_lane_load(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object],
    extra_mask: ast.AST | None,
    lanes: dict[int, str],
    masks: list[str],
) -> ast.AST:
    per_dim = SubscriptIndexing.compute_per_dim_indexing(
        state, tensor, subscript, extra_mask
    )
    loaded = expr_from_string(
        f"tl.load({state.device_function.tensor_arg(tensor).name} + {{offset}}, "
        "{mask}, other=0)",
        offset=_position_lane_offset(state, tensor, per_dim, lanes),
        mask=_lane_mask(per_dim, masks),
    )
    if per_dim.broadcast_mask_expr is None:
        return loaded
    backend = CompileEnvironment.current().backend
    return expr_from_string(
        backend.where_expr(
            "{mask}", "{loaded}", backend.full_expr([], "0", tensor.dtype)
        ),
        mask=per_dim.broadcast_mask_expr,
        loaded=loaded,
    )


def _position_lane_store(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object],
    value: ast.AST,
    extra_mask: ast.AST | None,
    lanes: dict[int, str],
    masks: list[str],
) -> ast.AST:
    per_dim = SubscriptIndexing.compute_per_dim_indexing(
        state, tensor, subscript, extra_mask, for_store=True
    )
    return expr_from_string(
        f"tl.store({state.device_function.tensor_arg(tensor).name} + {{offset}}, "
        "{value}, {mask})",
        offset=_position_lane_offset(state, tensor, per_dim, lanes),
        value=value,
        mask=_lane_mask(per_dim, masks),
    )


@_decorators.codegen(store, "metal")
def _(state: CodegenState) -> ast.AST | None:
    # Metal delegates to the same PointerIndexingStrategy as Triton, except
    # at a position lane, and at a widened hl.arange() index, where it is
    # called once per part.  This produces tl.store(ptr + offset, val, mask);
    # the MSL walker translates it to Metal.
    tensor = state.proxy_arg(0)
    subscript = state.proxy_arg(1)
    assert isinstance(subscript, (list, tuple))
    ast_subscript = state.ast_args[1]
    assert isinstance(ast_subscript, (list, tuple))
    raw_value = state.ast_args[2]
    extra_mask = state.ast_args[3]
    assert isinstance(extra_mask, (type(None), ast.AST))

    if isinstance(tensor, torch.Tensor):
        device_fn = state.device_function
        device_fn.device_store_index += 1
        indexing_idx = device_fn.device_memory_op_index
        device_fn.device_memory_op_index += 1
        if isinstance(raw_value, FactoredValue) or any(
            isinstance(k, FactoredValue) for k in ast_subscript
        ):
            strategy = device_fn.get_indexing_strategy(indexing_idx)
            factored_store(
                state,
                tensor,
                [*subscript],
                [*ast_subscript],
                raw_value,
                lambda part_state, sub, part: strategy.codegen_store(
                    part_state, tensor, sub, part, extra_mask, None
                ),
            )
            return None
        value = state.ast_arg(2)
        # One rounding of float scalars stored to a float tensor: the
        # float rounding, with no integer in between.
        if tensor.dtype.is_floating_point:
            text = device_fn.float_rounding_expr(state.proxy_arg(2))
            if text is not None:
                value = expr_from_string(text)
        lanes, masks = _position_lane_indices(state, tensor, [*subscript])
        if lanes:
            return _position_lane_store(
                state, tensor, [*subscript], value, extra_mask, lanes, masks
            )
        strategy = device_fn.get_indexing_strategy(indexing_idx)
        # A store of an MPP group's tile carries the tile's view
        # (``mpp_matmul.tile_store_keyword``).
        return mpp_matmul.tile_store_keyword(
            state,
            strategy.codegen_store(
                state, tensor, [*subscript], value, extra_mask, None
            ),
        )
    raise exc.BackendUnsupported("metal", f"store target type: {type(tensor)}")


def _tile_index_load(
    state: CodegenState, subscript: list[object], extra_mask: ast.AST | None
) -> ast.AST | None:
    """A load of a ``tile.index`` value (``tile_m.index[:, None]`` in a
    causal mask), or None for any other load.  No tensor holds the index:
    its value is the ``tile_index`` op's own, the index variable read as the
    signed index dtype (``loop_ops``), and since a thread holds one index
    per tile dim, new axes and full slices leave that value as it is."""
    node = state.fx_node.args[0] if state.fx_node is not None else None
    if not (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target is tile_index
    ):
        return None
    if not all(idx is None or idx == slice(None) for idx in subscript):
        raise exc.BackendUnsupported(
            "metal", "a tile.index subscript other than new axes and ':'"
        )
    value = state.ast_arg(0)
    if extra_mask is None:
        return value
    return expr_from_string(
        CompileEnvironment.current().backend.where_expr("{mask}", "{value}", "0"),
        mask=extra_mask,
        value=value,
    )


def _record_inside_slices(
    state: CodegenState, tensor: torch.Tensor, subscript: list[object]
) -> None:
    """Record the index of each full ``:`` slice of *tensor* that no mask
    bounds as a module global (``INSIDE_SLICE_GLOBAL``): it walks positions
    0 to the dim's size, each inside the dim whatever else holds."""
    dims = [k for k in subscript if k is not None]
    if len(dims) != tensor.ndim or any(isinstance(k, torch.Tensor) for k in dims):
        return
    env = CompileEnvironment.current()
    name = state.device_function.tensor_arg(tensor).name
    for i, k in enumerate(dims):
        size = tensor.size(i)
        if k != slice(None) or env.known_equal(size, 1):
            continue
        block_id = env.allocate_reduction_dimension(size).block_id
        if (
            not state.codegen.active_device_loops.get(block_id)
            or state.codegen.mask_var(block_id) is not None
        ):
            continue
        index = state.codegen.index_var(block_id)
        state.codegen.ensure_module_statements(
            f"{INSIDE_SLICE_GLOBAL}{name}__{index} = {(name, index)!r}"
        )


@_decorators.codegen(load, "metal")
def _(state: CodegenState) -> ast.AST | FactoredValue:
    # Metal delegates to the same PointerIndexingStrategy as Triton, except
    # at a position lane, and at a widened hl.arange() index, where it is
    # called once per part.  This produces tl.load(ptr + offset, mask, other=0);
    # the MSL walker translates it to Metal.
    tensor = state.proxy_arg(0)
    subscript = state.proxy_arg(1)
    assert isinstance(subscript, (list, tuple))
    ast_subscript = state.ast_args[1]
    assert isinstance(ast_subscript, (list, tuple))
    extra_mask = state.ast_args[2]
    assert isinstance(extra_mask, (type(None), ast.AST))
    eviction_policy = state.ast_args[3] if len(state.ast_args) > 3 else None
    assert isinstance(eviction_policy, (type(None), ast.AST))

    if isinstance(tensor, torch.Tensor):
        index = _tile_index_load(state, [*subscript], extra_mask)
        if index is not None:
            return index
        if mpp_matmul.fenced(state.fx_node):
            state.add_statement(statement_from_string(f"{mpp_matmul.FENCE}()"))
        device_fn = state.device_function
        device_fn.device_load_index += 1
        indexing_idx = device_fn.device_memory_op_index
        device_fn.device_memory_op_index += 1
        if any(isinstance(k, FactoredValue) for k in ast_subscript):
            strategy = device_fn.get_indexing_strategy(indexing_idx)
            return factored_load(
                state,
                tensor,
                [*subscript],
                [*ast_subscript],
                lambda part_state, sub: strategy.codegen_load(
                    part_state, tensor, sub, extra_mask, eviction_policy, None
                ),
            )
        lanes, masks = _position_lane_indices(state, tensor, [*subscript])
        if lanes:
            return _position_lane_load(
                state, tensor, [*subscript], extra_mask, lanes, masks
            )
        strategy = device_fn.get_indexing_strategy(indexing_idx)
        loaded = strategy.codegen_load(
            state, tensor, [*subscript], extra_mask, eviction_policy, None
        )
        # Only a masked load keeps a slice's positions (``msl_ast_walker.
        # select_masked_loads``), and a record keys the kernel's launch plans
        # on its buffers' relations (``_MetalKernel._plan_keys_relations``).
        if any(
            (load := tl_load(node)) is not None and load_mask_other(load) is not None
            for node in ast.walk(loaded)
        ):
            _record_inside_slices(state, tensor, [*subscript])
        return loaded
    raise exc.BackendUnsupported("metal", f"load tensor type: {type(tensor)}")
