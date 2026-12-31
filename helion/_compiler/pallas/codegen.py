"""Pallas indexing codegen helpers."""

from __future__ import annotations

import ast
from itertools import starmap
import math
from typing import TYPE_CHECKING

import sympy
import torch
from torch._prims_common import is_integer_dtype

from helion import exc
from helion._compiler.ast_extension import expr_from_string
from helion._compiler.ast_extension import statement_from_string
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.host_function import HostFunction
from helion._compiler.pallas.dma import DmaTransfer
from helion._compiler.pallas.dma import allocate_dma_resources
from helion._compiler.pallas.dma import async_copy_statements
from helion._compiler.pallas.plan_tiling import pattern_value_dims
from helion._compiler.pallas.printer import rounding_stays_a_float
from helion._compiler.pallas.tensorcore_plan import PROJECTION_DTYPE_META
from helion._compiler.pallas.vmem_scalar_load import classify_vmem_scalar_load
from helion._compiler.pallas.vmem_scalar_load import emit_vmem_scalar_load

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence
    from typing import NoReturn

    from torch.fx.node import Node

    from helion._compiler.aten_lowering import LoweringContext
    from helion._compiler.inductor_lowering import CodegenState
    from helion._compiler.pallas.dma import DmaResources
    from helion._compiler.tile_strategy import DeviceLoopOrGridState
    from helion._compiler.tile_strategy import ForiLoopState


def _host_tensor_arg_name(state: CodegenState, tensor: torch.Tensor) -> str | None:
    """Return the Pallas argument name for a host-backed tensor."""
    from helion._compiler.host_function import HostFunction

    if tensor not in HostFunction.current().tensor_to_origin:
        return None
    return state.device_function.tensor_arg(tensor).name


def _memory_dtype(state: CodegenState, tensor: torch.Tensor) -> torch.dtype:
    if state.fx_node is None:
        return tensor.dtype
    return state.fx_node.meta.get(PROJECTION_DTYPE_META, tensor.dtype)


def memory_dtype_str(state: CodegenState, tensor: torch.Tensor) -> str:
    return CompileEnvironment.current().backend.dtype_str(_memory_dtype(state, tensor))


def projection_ref(state: CodegenState, tensor: torch.Tensor, name: str) -> str:
    # Bitcast before indexing. A bitcast of the loaded value would still
    # require Mosaic to issue an FP16 vector load.
    dtype = _memory_dtype(state, tensor)
    if dtype == tensor.dtype:
        return name
    return f"{name}.bitcast({CompileEnvironment.current().backend.dtype_str(dtype)})"


def _load_route(
    state: CodegenState, tensor: torch.Tensor
) -> tuple[str, str, list[object]]:
    arg_name = state.device_function.pallas_internal_scratch_name(tensor)
    if arg_name is None:
        arg_name = _host_tensor_arg_name(state, tensor)
    if arg_name is None:
        # Tensors computed by an enclosing device region are passed to an
        # inner loop as ordinary closure arguments, not host tensor arguments.
        arg_name = ast.unparse(state.ast_arg(0))
        active_name = arg_name
    else:
        active_name = vmem_name(state, arg_name)
    state.device_function.device_load_index += 1
    state.device_function.device_memory_op_index += 1
    assert state.fx_node is not None
    patterns = list(state.fx_node.meta.get("indexing_patterns") or ())
    return arg_name, active_name, patterns


def load_expr(
    state: CodegenState,
    subscript: list[object],
    tensor: torch.Tensor,
) -> ast.AST:
    """Emit a normal Pallas load or a selected TensorCore gather."""
    from helion import exc
    from helion._compiler.pallas.dma import emit_immediate_indirect_transfer
    from helion._compiler.pallas.gather import emit_gather
    from helion._compiler.pallas.tensorcore_plan import TENSORCORE_PLAN_META
    from helion._compiler.pallas.tensorcore_plan import DmaGatherPlan
    from helion._compiler.pallas.tensorcore_plan import OneHotGatherPlan

    arg_name, active_name, patterns = _load_route(state, tensor)
    device_fn = state.device_function
    assert state.fx_node is not None
    plan = state.fx_node.meta.get(TENSORCORE_PLAN_META)
    if isinstance(plan, DmaGatherPlan):
        dma_ref = memory_op_dma_scratch(state)
        if dma_ref is None:
            raise exc.InvalidConfig(
                "indirect DMA load was not admitted by the active scheduler"
            )
        emit_immediate_indirect_transfer(state, plan, arg_name)
        return select_gathered_by_load_mask(
            state, subscript, tensor, expr_from_string(f"{dma_ref}[...]")
        )
    active_name = projection_ref(state, tensor, active_name)
    if isinstance(plan, OneHotGatherPlan):
        return emit_gather(state, plan.plan, active_name)

    from helion._compiler.device_function import PallasMemorySpace
    from helion._compiler.pallas.plan_tiling import ContiguousRangeIndexPattern

    if (
        active_name == arg_name
        and device_fn.pallas_memory_space.get(id(tensor)) == PallasMemorySpace.HBM
        and (
            device_fn.is_pallas_remote_copy_operand(tensor)
            or any(
                isinstance(pattern, ContiguousRangeIndexPattern) for pattern in patterns
            )
        )
    ):
        return _hbm_load_expr(state, subscript, tensor, arg_name)

    parts, none_dims = index_parts(
        state,
        subscript,
        tensor,
        indexing_patterns=patterns,
        tensor_name=arg_name,
    )
    result = indexed_load(
        state,
        tensor,
        active_name,
        parts,
        patterns,
        subscript,
        masked=state.fx_node.args[2] is not None,
    )
    # Extracting a scalar removes its axis. The other axes can still be
    # clamped by the BlockSpec and need padding before a block-shaped mask.
    result = _padded_value_for_load(
        state, tensor, subscript, parts, result, ref_name=active_name
    )
    return _expanded_and_masked(state, subscript, tensor, result, none_dims)


def _check_scalar_tensor_index(entry: torch.Tensor) -> None:
    if not is_integer_dtype(entry.dtype):
        raise exc.BackendUnsupported(
            "pallas", "scalar tensor indices must have integer dtype"
        )


def scalar_tensor_offset(index: str, entry: torch.Tensor, extent: str) -> str:
    """An integer tensor used as a scalar coordinate of an unmasked access."""
    _check_scalar_tensor_index(entry)
    if entry.dtype.is_signed:
        # Only the roll uses the padded extent. A select keeps positive
        # addresses intact even outside the logical dimension.
        index = f"jnp.where(({index}) < 0, ({index}) + jnp.int32({extent}), ({index}))"
    # The divisor of a roll may be wider than the original index.
    return f"lax.convert_element_type({index}, jnp.int32)"


def scalar_extent(tensor: torch.Tensor, ref_name: str, dim: int) -> str:
    # A tiled access can pad a ref's untiled axis. Use the original
    # extent whenever it is known.
    from ..device_function import DeviceFunction

    extent = tensor.shape[dim]
    if isinstance(extent, int):
        return str(extent)
    if tensor in HostFunction.current().tensor_to_origin:
        return DeviceFunction.current().tensor_size(tensor, dim).name
    return f"{ref_name}.shape[{dim}]"


def root_grid_index(
    state: CodegenState,
    tensor: torch.Tensor,
    dim: int,
    entry: object,
    index: str | None = None,
) -> str:
    """Address a scalar root grid panel on a full tensor, as the launcher does.

    Keep the grid coordinate signed for arithmetic in the body. Only the
    access can resolve a negative index, using this tensor's logical extent
    before any host padding.
    """
    if index is None:
        index = state.device_function.literal_expr(entry)
    env = CompileEnvironment.current()
    grids = env.config_spec.literal_root_grid_steps
    if not grids or not isinstance(entry, torch.SymInt):
        return index
    # A derived coordinate such as i + 1 takes the scalar DMA path. Wrap
    # the result of the expression once, after all its arithmetic.
    from ..indexing_strategy import scalar_index_may_be_negative

    expr = entry._sympy_()
    for symbol in expr.free_symbols:
        bid = env.get_block_id(symbol)
        if bid is None or bid not in grids:
            continue
        begin, step = env.loop_starts[bid][0]
        if (
            isinstance(begin, int)
            and begin >= 0
            and isinstance(step, int)
            and step >= 0
            # Division and remainder by a positive literal preserve
            # nonnegativity. An offset like i - 1 need not.
            and (expr == symbol or not scalar_index_may_be_negative(entry))
        ):
            continue
        extent = state.device_function.tensor_size(tensor, dim).name
        wrapped = f"jnp.where(({index}) < 0, ({index}) + {extent}, ({index}))"
        return f"jnp.clip({wrapped}, 0, {extent} - 1)"
    return index


def prepare_scalar_access(
    state: CodegenState,
    tensor: torch.Tensor,
    ref_name: str,
    parts: list[str],
    entries: list[object],
    masked: bool,
) -> list[str]:
    """Normalize scalar addresses in place and return the logical bounds checks."""
    checks = []
    dim = -1
    for pos, entry in enumerate(entries):
        if entry is None:
            continue
        dim += 1
        if isinstance(entry, torch.fx.Node):
            entry = entry.meta.get("val")
        if not isinstance(entry, torch.Tensor) or entry.ndim != 0:
            continue
        # A grid map or DMA uses a safe panel address. The local window
        # has index zero, but a masked consumer needs the original offset.
        staged = parts[dim] == "0" and not isinstance(entries[pos], torch.fx.Node)
        if staged and not masked:
            continue
        extent = scalar_extent(tensor, ref_name, dim)
        raw = _scalar_index_code(state, entry, pos, None) if staged else parts[dim]
        index = f"({raw})"
        if masked:
            if isinstance(tensor.shape[dim], int) and tensor.shape[dim] == 0:
                # The reference still needs one physical lane, even
                # though the logical bound masks every value.
                state.device_function.pallas_pad_info.setdefault(
                    id(tensor), {}
                ).setdefault(dim, {})
            _check_scalar_tensor_index(entry)
            # Check before narrowing a wide offset. Strong constants also
            # promote narrow indices when the extent exceeds their range.
            inside = f"(({index} >= jnp.int32(0)) & ({index} < jnp.int32({extent})))"
            checks.append(inside)
            if staged:
                continue
            parts[dim] = (
                f"lax.convert_element_type(jnp.where({inside}, {index}, 0), jnp.int32)"
            )
        else:
            parts[dim] = scalar_tensor_offset(index, entry, extent)

    return checks


def indexed_load(
    state: CodegenState,
    tensor: torch.Tensor,
    ref_name: str,
    index_parts: list[str],
    patterns: list[object],
    entries: list[object],
    *,
    masked: bool,
) -> ast.AST:
    """Prepare scalar tensor indices before either a direct load or a roll.

    A signed index in an unmasked subscript counts from the logical end,
    before any lane padding. With an explicit mask every tensor offset
    must lie inside its dimension (see ``zero_dim_indices_under_a_mask``).
    """
    load = classify_vmem_scalar_load(
        state,
        tensor,
        index_parts,
        patterns,
        [entry for entry in entries if entry is not None],
    )
    parts = [*index_parts]
    checks = prepare_scalar_access(state, tensor, ref_name, parts, entries, masked)
    if load is None:
        value = expr_from_string(f"{ref_name}[{', '.join(parts)}]")
    else:
        value = emit_vmem_scalar_load(tensor, ref_name, parts, load)
    return select_by_mask(value, " & ".join(checks), tensor.dtype) if checks else value


def with_unit_axes(block: ast.AST, none_dims: list[int]) -> ast.AST:
    """A block read from a ref, with the unit axes that the ``None`` entries
    of its subscript make (``index_parts`` returns their dims, in order)."""
    for dim in none_dims:
        block = expr_from_string(f"jnp.expand_dims({{block}}, axis={dim})", block=block)
    return block


def without_unit_axes(value: ast.AST, none_dims: list[int]) -> ast.AST:
    """A value of a subscript's shape as the block that a ref takes: without
    the unit axes of the subscript's ``None`` entries, which index no dim of
    the ref (``index_parts`` leaves them out of the index)."""
    if not none_dims:
        return value
    axes = ", ".join(map(str, none_dims))
    return expr_from_string(f"jnp.squeeze({{value}}, axis=({axes},))", value=value)


def _expanded_and_masked(
    state: CodegenState,
    subscript: list[object],
    tensor: torch.Tensor,
    result: ast.AST,
    none_dims: list[int],
) -> ast.AST:
    """A loaded block as the value of its load: with the unit axes of the
    subscript's ``None`` entries, then masked.  The mask is shaped for the
    value with those axes (``_load_mask_expr``), so it comes last."""
    result = with_unit_axes(result, none_dims)
    mask_expr = _load_mask_expr(state, subscript, tensor)
    if mask_expr is not None:
        result = select_by_mask(result, mask_expr, _memory_dtype(state, tensor))
    return result


def select_by_mask(value: ast.AST, mask: str | ast.AST, dtype: torch.dtype) -> ast.AST:
    """``value`` with a zero of ``dtype`` in the elements that ``mask``
    excludes.

    A select, not a multiply by the mask: ``0 * nan`` and ``0 * inf`` are
    NaN, so a multiply lets a value that is not finite in an excluded
    element into the result.  ``mask`` is shaped for ``value``: a tile's
    mask cast to ``dtype`` (an expression's text), or the boolean value of
    an ``extra_mask``.  ``jnp.where`` reads any nonzero as true, and the
    result has the dtype a multiply by the cast mask gives.
    """
    backend = CompileEnvironment.current().backend
    return expr_from_string(
        backend.where_expr("{mask}", "{value}", backend.full_expr([], "0", dtype)),
        mask=expr_from_string(f"({mask})") if isinstance(mask, str) else mask,
        value=value,
    )


def mask_in_block_dims(
    mask: ast.AST,
    mask_arg: object,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    op: str,
) -> ast.AST:
    """An ``extra_mask`` as a select over the block of ``subscript`` takes it.

    The select has to give a value of the block's shape, which is all a ref
    takes.  A mask of the block's dims, or of fewer, broadcasts to it.  Dims
    of one element ahead of the block's are dropped, as an assignment drops
    them from its value and as reference mode drops them from the mask.  A
    mask that is known not to fit is declined: another dim ahead, more than
    one element where the block has one (the dim of a ``None``), or a size
    that is known and is not the block's.  Sizes that are not known are
    left to JAX's broadcast.
    """
    from helion import exc
    from helion._compiler.indexing_strategy import SubscriptIndexing

    if not isinstance(mask_arg, torch.Tensor):
        return mask
    block_shape = SubscriptIndexing.compute_shape(tensor, list(subscript))
    ahead = max(mask_arg.ndim - len(block_shape), 0)
    env = CompileEnvironment.current()
    fits = all(env.known_equal(size, 1) for size in mask_arg.shape[:ahead])
    for size, block in zip(
        reversed(mask_arg.shape[ahead:]), reversed(block_shape), strict=False
    ):
        if env.known_equal(size, block) or env.known_equal(size, 1):
            continue
        if env.known_equal(block, 1) or (
            isinstance(size, int) and isinstance(block, int)
        ):
            fits = False
    if not fits:
        raise exc.BackendUnsupported(
            "pallas",
            f"an extra_mask on {op} whose dims are not the block's",
        )
    if not ahead:
        return mask
    if ahead == mask_arg.ndim and mask_arg.dtype.itemsize != 4:
        # Mosaic cannot squeeze a sub-32-bit lane to a scalar. Widen the
        # truth value so fractional, nonzero masks keep their meaning.
        mask = expr_from_string(
            "lax.convert_element_type({mask} != 0, jnp.int32)", mask=mask
        )
    return expr_from_string(f"{{mask}}[{', '.join(['0'] * ahead)}]", mask=mask)


def select_gathered_by_load_mask(
    state: CodegenState,
    subscript: list[object] | tuple[object, ...],
    tensor: torch.Tensor,
    block: ast.AST,
) -> ast.AST:
    """A gathered ``block`` with 0 in the lanes that the load's tiles mask.

    The value of a load is 0 there, and what reads it relies on that (a sum
    does not mask again).  A gather fills those lanes: with the table's own
    elements past a tile of the subscript, and with row 0 past a tile of the
    index tensor, whose index is 0 there.

    ``block`` is the gathered value ahead of the unit axes of the subscript's
    ``None`` entries, and the mask is laid out for that, so the select does
    not depend on where the gather puts those axes.

    A tile of a flattened loop in the subscript has no term
    (``_tile_of_a_flattened_loop``); the terms of the index tensor's tiles
    stay.
    """
    mask_expr = _load_mask_expr(
        state, [*subscript], tensor, unit_axes=False, skip_flattened_tiles=True
    )
    if mask_expr is None:
        return block
    return select_by_mask(block, mask_expr, _memory_dtype(state, tensor))


def _hbm_load_expr(
    state: CodegenState,
    subscript: list[object],
    tensor: torch.Tensor,
    name: str,
) -> ast.AST:
    """Stage one directly accessed HBM region into VMEM.

    Remote-copy destinations and dynamic contiguous windows can intentionally
    remain in HBM. Mosaic cannot load an HBM Ref directly, so materialize the
    selected region at the exact source-level load. Emitting the DMA here
    preserves ordering with nearby remote-copy waits and avoids changing the
    placement of unrelated tensor arguments.
    """
    assert state.fx_node is not None
    value = state.fx_node.meta.get("val")
    if not isinstance(value, torch.Tensor):
        raise RuntimeError("Pallas HBM load has no tensor result metadata")

    patterns = list(state.fx_node.meta.get("indexing_patterns") or ())
    parts, none_dims = index_parts(
        state,
        subscript,
        tensor,
        indexing_patterns=patterns,
        pipeline_scalar_indices_local=False,
        raw_hbm_ref=True,
    )
    checks = prepare_scalar_access(
        state, tensor, name, parts, subscript, state.fx_node.args[2] is not None
    )
    scratch_shape = list(value.shape)
    for dim in reversed(none_dims):
        scratch_shape.pop(dim)
    if not scratch_shape:
        raise NotImplementedError("Pallas cannot DMA a scalar HBM load into VMEM")

    transfer = DmaTransfer(
        tensor=tensor,
        subscript=tuple(subscript),
        direction="load",
    )
    resources = allocate_dma_resources(
        state.device_function,
        transfer,
        vmem_shape=tuple(scratch_shape),
        buffer_count=1,
        scratch_hint=f"{name}_load",
        semaphore_hint=f"{name}_load_sem",
    )
    source = f"{name}.at[{', '.join(parts)}]"
    for statement in async_copy_statements(
        state,
        source,
        resources.scratch,
        resources.semaphore,
        ("start", "wait"),
        f"{name}_load_copy",
    ):
        state.codegen.add_statement(statement)

    result = expr_from_string(f"{resources.scratch}[...]")
    if checks:
        result = select_by_mask(result, " & ".join(checks), tensor.dtype)
    return _expanded_and_masked(state, subscript, tensor, result, none_dims)


def resident_ref_load_expr(
    state: CodegenState,
    subscript: list[object],
    tensor: torch.Tensor,
) -> ast.AST:
    """Keep a proven direct VMEM load as a Pallas Ref."""
    from helion import exc
    from helion._compiler.device_function import PallasMemorySpace
    from helion._compiler.pallas.dma import emit_immediate_indirect_transfer
    from helion._compiler.pallas.tensorcore_plan import TENSORCORE_PLAN_META
    from helion._compiler.pallas.tensorcore_plan import DmaGatherPlan
    from helion._compiler.pallas.tensorcore_plan import OneHotGatherPlan

    arg_name, name, _patterns = _load_route(state, tensor)
    device_fn = state.device_function

    assert state.fx_node is not None
    plan = state.fx_node.meta.get(TENSORCORE_PLAN_META)
    if isinstance(plan, DmaGatherPlan):
        dma_ref = memory_op_dma_scratch(state)
        if dma_ref is None:
            raise exc.InvalidConfig(
                "resident Ref indirect gather was not admitted by a DMA scheduler"
            )
        emit_immediate_indirect_transfer(state, plan, arg_name)
        # A view can read the scratch directly, bypassing load_expr.
        # Clear padding before passing the ref to any such consumer.
        if mask := _load_mask_expr(
            state, subscript, tensor, unit_axes=False, skip_flattened_tiles=True
        ):
            value = select_by_mask(
                expr_from_string(f"{dma_ref}[...]"), mask, tensor.dtype
            )
            state.codegen.add_statement(
                statement_from_string(f"{dma_ref}[...] = {{value}}", value=value)
            )
        return expr_from_string(dma_ref)
    if isinstance(plan, OneHotGatherPlan):
        raise exc.InvalidConfig(
            "resident Ref indirect gather requires the indirect DMA access mode"
        )
    parts, none_dims = index_parts(state, subscript, tensor)
    if none_dims or len(parts) != tensor.ndim:
        raise exc.InvalidConfig("resident Ref producer must preserve rank")
    if name == arg_name and (
        device_fn.pallas_memory_space.get(id(tensor)) is not PallasMemorySpace.VMEM
    ):
        raise exc.InvalidConfig("resident Ref producer did not resolve to VMEM")
    return expr_from_string(f"{name}.at[{', '.join(parts)}]")


def maybe_codegen_resident_prep_cache_read(
    ctx: LoweringContext, node: Node
) -> ast.AST | None:
    """Return a prep-cache read for an active resident-prep descriptor, if any."""
    from helion._compiler.compile_environment import CompileEnvironment
    from helion._compiler.generate_ast import GenerateAST
    from helion._compiler.pallas.compact_worklist import metadata_ref_for_field

    if not isinstance(ctx.cg, GenerateAST):
        return None
    lowering = ctx.cg.resident_prep_lowering_for_node(node)
    if lowering is None:
        return None
    env = CompileEnvironment.current()
    decision = env.compact_worklist_resident_cache_decision
    plan = env.compact_worklist_plan
    if (
        decision is None
        or not decision.active
        or plan is None
        or plan.ordered_axis is None
    ):
        return None
    ordered_block_id = plan.ordered_axis.block_id
    block_size = ctx.cg.device_function.block_size_var(ordered_block_id)
    if block_size is None:
        return None
    assert decision.resident_key_fields == ("range_start",)
    offset = ctx.cg.offset_var(ordered_block_id)
    range_start_ref = f"{metadata_ref_for_field(plan, 'range_start')}[_wid]"
    local_ordered = f"pl.ds(({offset}) - ({range_start_ref}), {block_size})"
    rank = len(lowering.hoist.perm)
    window_elts = [local_ordered]
    window_elts.extend(":" for _ in range(rank - 1))
    read = f"{lowering.cache_name}[{', '.join(window_elts[p] for p in lowering.hoist.perm)}]"
    return expr_from_string(read)


def _tile_mask_term(
    state: CodegenState,
    block_id: int,
    sizes: Sequence[int | torch.SymInt],
    value_dim: int,
    dtype_str: str,
) -> str | None:
    """The mask of ``block_id``'s tile, cast to ``dtype_str`` and laid out
    for dim ``value_dim`` of a value of ``sizes``; ``None`` when the tile's
    loop has no mask.

    Where a tile of a flattened loop is among the value's dims, the term of
    another tile is laid out by the value's rank: ``expand_str`` works from
    the compact shape, which groups the flattened tiles' dims that the value
    keeps apart (``_tile_of_a_flattened_loop``)."""
    mask_var = state.codegen.mask_var(block_id)
    if mask_var is None:
        return None
    env = CompileEnvironment.current()
    if env.is_jagged_tile(block_id):
        # Along this dim: the value may have the tile's size at another
        # one as well.
        mask_shape = env.jagged_tile_mask_shapes[block_id]
        expand = state.tile_strategy.jagged_tile_expand_str(
            mask_shape, sizes, value_dim
        )
    elif not _tile_of_a_flattened_loop(state, block_id) and any(
        (size_block_id := env.resolve_block_id(size)) is not None
        and _tile_of_a_flattened_loop(state, size_block_id)
        for size in sizes
    ):
        expand = (
            "["
            + ", ".join(":" if d == value_dim else "None" for d in range(len(sizes)))
            + "]"
            if len(sizes) > 1
            else ""
        )
    else:
        expand = state.tile_strategy.expand_str(sizes, value_dim)
    return f"({mask_var}.astype({dtype_str}){expand})"


def _tile_of_a_flattened_loop(state: CodegenState, block_id: int) -> bool:
    """Whether ``block_id``'s tile is one of the tiles that a flattened loop
    walks together.  That loop's mask is one vector over the flattened block
    (1,024 lanes for blocks of 8 and 128), in the order of the flattened
    elements, while a Pallas value keeps each tile's dim
    (``PallasBackend.flattened_tile_shares_one_index``): neither the layout
    of ``_tile_mask_term`` nor a reshape to the tiles' blocks puts a lane's
    mask on its element.  The masks of a gather and of a store through an
    index tensor leave such a tile out, as origin/main does, and keep the
    terms of the other tiles, laid out by the value's rank; a plain load
    under such a mask raises JAX's broadcasting error, on origin/main as
    here."""
    from helion._compiler.tile_strategy import FlattenedTileStrategy

    strategy = state.tile_strategy.block_id_to_strategy.get_any(block_id)
    return isinstance(strategy, FlattenedTileStrategy) and len(strategy.block_ids) > 1


def index_tensor_mask_terms(
    state: CodegenState,
    index: torch.Tensor,
    sizes: Sequence[int | torch.SymInt],
    first_dim: int,
    dtype_str: str,
) -> list[str]:
    """The masks of the tiles that make the dims of ``index``, the index
    tensor of a gather or of a store through one, each laid out for its dim
    of a value of ``sizes`` whose dims from ``first_dim`` on are the index
    tensor's.

    Each dim of the index tensor that is a tile with a mask gets a term,
    whether or not the tile covers the index tensor: the lanes past the
    tile's range, and the padding past the index tensor's end, hold the
    index 0, which names a row of the table or of the store's target.  Not
    a tile whose mask is deferred to the consumer, nor a compact-worklist
    row tile whose unowned rows can never reach a store
    (``ordered_carry.unowned_rows_never_stored``), nor a tile of a flattened
    loop (``_tile_of_a_flattened_loop``); where such a tile is among the
    value's dims, ``_tile_mask_term`` lays a term out by the value's rank.
    """
    from helion._compiler.pallas.ordered_carry import unowned_rows_never_stored

    assert state.fx_node is not None
    deferred = state.fx_node.meta.get("pallas_deferred_mask_block_ids") or frozenset()
    env = CompileEnvironment.current()
    terms: list[str] = []
    for index_dim, size in enumerate(index.size()):
        block_id = env.get_block_id(size)
        if (
            block_id is None
            or block_id in deferred
            or unowned_rows_never_stored(state, block_id)
            or _tile_of_a_flattened_loop(state, block_id)
        ):
            continue
        term = _tile_mask_term(state, block_id, sizes, first_dim + index_dim, dtype_str)
        if term is not None:
            terms.append(term)
    return terms


def _load_mask_expr(
    state: CodegenState,
    subscript: list[object],
    tensor: torch.Tensor,
    *,
    unit_axes: bool = True,
    skip_flattened_tiles: bool = False,
) -> str | None:
    """Build a mask expression for a Pallas load to zero out-of-bounds data.

    Iterates over the indexing patterns for this load.  For each TilePattern
    whose loop range does not match the tensor's dimension size (e.g.
    data-dependent bounds, constexpr sub-ranges), generates a mask term so
    that out-of-tile positions are zeroed.

    Only applies to dimensions that are ds-padded (the ref is padded to a
    multiple of block_size).  Grid/tile dimensions where BlockSpecs size the
    ref to the actual remainder are not masked — a block-sized mask would
    cause a shape mismatch against the smaller ref. Nor is a compact-worklist
    row tile whose unowned rows can never reach a store
    (``ordered_carry.unowned_rows_never_stored``).

    An index tensor (a gather) makes dims of the value as well; the terms
    of its tiles are ``index_tensor_mask_terms``'.

    The mask is laid out for the loaded value, or with ``unit_axes=False``
    for that value without the unit axes of the subscript's ``None`` entries.
    With ``skip_flattened_tiles`` a tile of a flattened loop in the
    subscript has no term (``_tile_of_a_flattened_loop``).
    """
    from helion._compiler.pallas.ordered_carry import unowned_rows_never_stored
    from helion._compiler.pallas.plan_tiling import TensorIndexPattern
    from helion._compiler.pallas.plan_tiling import TilePattern

    assert state.fx_node is not None
    output_val = state.fx_node.meta.get("val")
    if not isinstance(output_val, torch.Tensor):
        return None

    indexing_patterns = _get_indexing_patterns(state, tensor)
    output_sizes = [*output_val.size()]
    if not unit_axes:
        value_dim = 0
        unit_dims: set[int] = set()
        for idx, pattern in zip(subscript, indexing_patterns, strict=True):
            if idx is None:
                unit_dims.add(value_dim)
            value_dim += pattern_value_dims(pattern)
        output_sizes = [
            size for dim, size in enumerate(output_sizes) if dim not in unit_dims
        ]
    # Dims whose mask has been deferred to a downstream ``_mask_to`` by
    # ``defer_pallas_load_masks`` -- masked later in the consumer layout instead.
    deferred = state.fx_node.meta.get("pallas_deferred_mask_block_ids") or frozenset()
    mask_exprs: list[str] = []
    # The predicate for a raw copy only selects between 16-bit words.
    # Keep it at index width through the reshape and broadcast.
    mask_dtype = (
        torch.int32 if PROJECTION_DTYPE_META in state.fx_node.meta else tensor.dtype
    )
    dtype_str = CompileEnvironment.current().backend.dtype_str(mask_dtype)
    out_dim = 0
    tensor_dim = 0

    for idx, pattern in zip(subscript, indexing_patterns, strict=True):
        if idx is None:
            out_dim += int(unit_axes)
            continue

        if isinstance(pattern, TilePattern):
            block_id = pattern.block_id
            # Skip masking for size-1 (broadcast) dims: a single element is
            # always valid, and applying a block-sized mask would broadcast
            # the dim from 1 to block_size, causing shape mismatches.
            dim_size = tensor.shape[tensor_dim]
            if (
                block_id not in deferred
                and (not isinstance(dim_size, int) or dim_size > 1)
                and _tile_needs_mask(state, block_id, tensor, tensor_dim)
                and not unowned_rows_never_stored(state, block_id)
                and not (
                    skip_flattened_tiles and _tile_of_a_flattened_loop(state, block_id)
                )
            ):
                term = _tile_mask_term(
                    state, block_id, output_sizes, out_dim, dtype_str
                )
                if term is not None:
                    mask_exprs.append(term)
        elif isinstance(pattern, TensorIndexPattern):
            assert isinstance(idx, torch.Tensor)
            mask_exprs.extend(
                index_tensor_mask_terms(state, idx, output_sizes, out_dim, dtype_str)
            )

        # TODO(dunfanlu): Do other patterns beside TilePattern require masking?

        out_dim += pattern_value_dims(pattern)
        tensor_dim += 1

    if not mask_exprs:
        return None
    return "*".join(mask_exprs)


def _iter_dma_scratch_loops(
    state: CodegenState, name: str
) -> Iterator[tuple[DeviceLoopOrGridState, str]]:
    """Yield ``(loop, scratch_ref_name)`` for every active loop that DMA-routes
    ``name`` through a VMEM scratch."""
    from helion._compiler.tile_strategy import EmitPipelineLoopState
    from helion._compiler.tile_strategy import ForiLoopState

    for loops in state.codegen.active_device_loops.values():
        for loop in loops:
            if isinstance(loop, (EmitPipelineLoopState, ForiLoopState)):
                mapping = getattr(loop, "_tensor_to_dma_scratch", None)
                if mapping and name in mapping:
                    yield loop, mapping[name]


def _find_dma_scratch_loop(
    state: CodegenState, name: str
) -> tuple[DeviceLoopOrGridState | None, str]:
    """Find the active loop that DMA-routes ``name`` and its scratch ref.

    Returns ``(loop, scratch_ref_name)`` for the first matching active loop, or
    ``(None, name)`` when the tensor is not scratch-routed.

    The pipeline planner keeps conflicting nested windows on the
    ordinary reference so their accesses share a single backing store.
    """
    return next(_iter_dma_scratch_loops(state, name), (None, name))


def _decline_new_axis_write_staged_twice() -> NoReturn:
    from helion import exc

    raise exc.BackendUnsupported(
        "pallas",
        "a new axis (None) in the subscript of a store or an atomic into a "
        "tensor that two nested loops stage",
    )


def note_new_axis_write(state: CodegenState, tensor: torch.Tensor) -> None:
    """Refuse new-axis writes if two nested schedulers still stage the
    same reference. Remember earlier stores for note_staging_loop."""
    device_function = state.device_function
    name = device_function.pallas_tensor_ref_name(tensor)
    if name in device_function.pallas_staged_twice:
        _decline_new_axis_write_staged_twice()
    device_function.pallas_new_axis_writes.add(name)


def decline_paired_tile_index_store(
    state: CodegenState,
    subscript: list[object] | tuple[object, ...],
    tensor: torch.Tensor,
    value: object,
) -> None:
    """A store of a tensor through a 0-d index tensor and one tile more
    than once, ``out[z, tile.index, tile.index] = y[tile]``.  A
    ``tile.index`` in a subscript arrives as its tile, so two of them
    address the block ``tile x tile``, a dim each, which is how a number is
    stored.  Beside a 0-d index tensor the value is typed as eager lays it
    out, the index tensors paired up, with fewer dims than that block:
    which of the two layouts the value has is not decided, and the store
    is declined."""
    from collections import Counter

    from helion import exc
    from helion._compiler.pallas.plan_tiling import TilePattern

    patterns = _get_indexing_patterns(state, tensor)
    times = Counter(
        pattern.block_id for pattern in patterns if isinstance(pattern, TilePattern)
    )
    if not times or max(times.values()) < 2:
        return
    if not any(
        isinstance(entry, torch.Tensor) and entry.ndim == 0 for entry in subscript
    ):
        return
    region_ndim = sum(pattern_value_dims(pattern) for pattern in patterns)
    if isinstance(value, torch.Tensor) and 0 < value.ndim < region_ndim:
        raise exc.BackendUnsupported(
            "pallas",
            "a store of a tensor through a 0-d index tensor and one tile's "
            f"index more than once: the value has {value.ndim} dim(s) where "
            f"the stored block has {region_ndim}, and whether the index "
            "tensors pair up or index a dim each is not decided",
        )


def note_staging_loop(state: CodegenState, names: Iterable[str]) -> None:
    """A loop that is about to open stages the tensors ``names``: the other
    half of ``note_new_axis_write``."""
    device_function = state.device_function
    for name in names:
        if next(_iter_dma_scratch_loops(state, name), None) is None:
            continue
        if name in device_function.pallas_new_axis_writes:
            _decline_new_axis_write_staged_twice()
        device_function.pallas_staged_twice.add(name)


def _tensor_routed_to_dma_scratch(state: CodegenState, tensor: torch.Tensor) -> bool:
    """True if ``tensor``'s store destination ref is a pipeline/fori DMA scratch."""
    name = _host_tensor_arg_name(state, tensor)
    if name is None:
        return False
    return _find_dma_scratch_loop(state, name)[0] is not None


def _clamped_dims(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    index_parts: list[str],
    ref_name: str | None,
) -> list[tuple[int | str, int] | None]:
    """Per dim of the loaded or stored value, without the unit axes of its
    ``None`` entries: ``(dim_size, block_size)`` where the launcher's
    BlockSpec clamp makes the kernel ref smaller than the tile, else ``None``.
    An entry that selects one element has no item; an index tensor has one
    per dim of its own.

    The launcher clamps each BlockSpec dimension to
    ``min(block_size, tensor.shape[d])``.  Only grid-tiled dimensions that
    produce ``:`` in the generated Pallas index are affected; dimensions
    indexed via ``pl.ds()`` are ds-padded instead of clamped.

    A symbolic extent may be clamped by the launcher at each call. Loads and
    stores resolve that extent on the ref's original axis. A gather can
    replace one table axis with several index axes in the value.
    """
    from helion._compiler.compile_environment import CompileEnvironment
    from helion._compiler.pallas.plan_tiling import TilePattern

    assert state.fx_node is not None
    patterns = state.fx_node.meta.get("indexing_patterns")
    if patterns is None:
        return []

    env = CompileEnvironment.current()
    clamps: list[tuple[int | str, int] | None] = []
    tensor_dim = 0

    for idx, pattern in zip(subscript, patterns, strict=True):
        if idx is None:
            continue

        clamp = None
        if isinstance(pattern, TilePattern) and index_parts[tensor_dim] == ":":
            block_size = env.block_sizes[pattern.block_id].from_config(state.config)
            dim_size = tensor.shape[tensor_dim]
            if isinstance(block_size, int):
                if isinstance(dim_size, torch.SymInt):
                    if ref_name is not None:
                        clamp = (f"{ref_name}.shape[{tensor_dim}]", block_size)
                elif dim_size < block_size:
                    clamp = (dim_size, block_size)

        # One entry per dim of the value this subscript entry makes: none for
        # an entry that selects one element, which leaves the value no such
        # dim to slice or pad.
        clamps.extend([clamp] * pattern_value_dims(pattern))
        tensor_dim += 1

    return clamps


def scalar_in_tensor_dtype(
    tensor: torch.Tensor, value: ast.AST, value_arg: object, *, promoted: bool = False
) -> ast.AST:
    """A scalar to store, in the tensor's dtype: a ref takes its own dtype
    only.  A kernel's scalars are float32, int32 or bool, and so is what is
    computed from them; a number written in the kernel takes any dtype of its
    kind.  A tensor value has the dtype that type propagation gave it.

    ``promoted`` says that the scalar meets a value of the tensor's dtype
    before the store (an atomic's previous value: ``prev + value``,
    ``jnp.maximum(prev, value)``, the ``jnp.where`` of a compare-and-swap):
    where JAX's promotion of the two gives the tensor's dtype the scalar is
    left as it is (a bool beside anything, an int beside float32, a written
    int beside any number).

    One integer scalar is no int32 in the text: the rounding of a float
    scalar (``math.floor(s)``) and arithmetic over one, which the printer
    leaves a float (``printer.rounding_stays_a_float``).  A tensor of
    integers has no right way to take it from device code: a float32 does
    not go into a ref of integers; converted, a float saturates where an
    integer wraps (-3 is 253 in a uint8), arithmetic over it was made in
    float32 and has lost the integers past 2**24, and one past the int32
    range gets a value where eager raises.  It is refused by name, in every
    position (a store, an atomic's operand).  A rounding that a host
    statement computed is the host's integer, taken as any integer scalar,
    and a float tensor takes the float."""
    if isinstance(value_arg, torch.Tensor):
        return value
    dtype = tensor.dtype
    if (
        not dtype.is_floating_point
        and dtype != torch.bool
        and rounding_stays_a_float(value_arg)
    ):
        from helion import exc

        assert isinstance(value_arg, torch.SymInt)
        raise exc.BackendUnsupported(
            "pallas",
            f"scalar expression {value_arg._sympy_()} for a tensor of {dtype} "
            "(the rounding of a float scalar stays a float in device code; "
            "compute it in a host statement above the device loop and use "
            "that name)",
        )
    if isinstance(value_arg, (torch.SymBool, bool)):
        same = promoted or dtype == torch.bool
    elif isinstance(value_arg, torch.SymInt):
        same = dtype == torch.int32 or (promoted and dtype == torch.float32)
    elif isinstance(value_arg, torch.SymFloat):
        same = dtype == torch.float32
    elif isinstance(value_arg, int):
        same = dtype != torch.bool and (promoted or not dtype.is_floating_point)
    else:
        same = dtype.is_floating_point
    if same:
        return value
    backend = CompileEnvironment.current().backend
    return expr_from_string(
        backend.cast_expr("{value}", backend.dtype_str(dtype)), value=value
    )


def float_number_is_converted(
    tensor: torch.Tensor,
    number: object,
    *,
    stored_as_float: bool,
    use: str,
    assigned: bool = False,
) -> bool:
    """Whether a float number on its way into an integer tensor (a store's
    value, an atomic's operand) is converted to the tensor's dtype
    (``True``), or left a float (``False``).  Any other number, and any
    number for a tensor that is not of integers (floating-point, complex,
    bool), is converted, but for the cases under ``assigned``.

    Reference mode converts such a number with ``torch.as_tensor(number,
    dtype=tensor.dtype)``, which raises for a float that the dtype does not
    hold: one past its range (``1e10``; ``300.5`` for an 8-bit dtype), a
    negative one for an unsigned dtype, a NaN.  The conversion in generated
    code gives such a float some value.  So a float is converted only where
    it is written in the kernel and the dtype holds it.

    ``stored_as_float``: left a float, the number would reach the ref as
    one, which a ref of integers does not take: a store, and every atomic
    but the sum, whose result is cast, and the expected value of a
    compare-and-swap, which is only compared.  There a float that is not
    converted is refused by name (``use`` says what it is): one that the
    dtype does not hold, and a scalar argument, whose value is not known
    when the kernel is compiled.  In the sum and as the expected value, a
    written float that the dtype does not hold stays a float (the sum is
    made in float and converted once; no element equals the expected
    value), and a scalar argument is converted, as a float that the dtype
    holds is.

    ``assigned``: the number is the value of a plain store.  Eager's
    assignment also raises for a finite number past the range of a
    floating-point dtype (``65504`` for float16), where the conversion of
    an atomic's operand gives an infinity.  A kernel's float scalar is a
    float32 and its int scalar an int32, so for a float16 or bfloat16
    tensor a float argument is refused as well, for a float16 tensor an
    int argument too (bfloat16 holds every int32), and so is a written
    number, float or int, past the dtype's range.  (No kernel runs with an
    8-bit float tensor: the launcher does not convert one.)
    """
    from helion import exc

    dtype = tensor.dtype
    argument = isinstance(number, torch.SymFloat)
    kind = "a float" if argument else "an int"
    unknown = (
        f"{kind} scalar that is not written in the kernel as {use} a tensor "
        f"of {dtype}: whether the dtype holds its value is not known when "
        "the kernel is compiled"
    )
    unheld = (
        f"the number {number!r} as {use} a tensor of {dtype}, which does not hold it"
    )
    if dtype.is_complex or dtype == torch.bool:
        return True
    if dtype.is_floating_point:
        if assigned and dtype in (torch.float16, torch.bfloat16):
            int_argument = isinstance(number, torch.SymInt)
            if argument or (int_argument and not _float_dtype_holds(dtype, 2**31)):
                raise exc.BackendUnsupported("pallas", unknown)
            if isinstance(number, (int, float)) and not _float_dtype_holds(
                dtype, number
            ):
                raise exc.BackendUnsupported("pallas", unheld)
        return True
    if isinstance(number, float):
        if _dtype_holds(dtype, number):
            return True
        if not stored_as_float:
            return False
        raise exc.BackendUnsupported("pallas", unheld)
    if argument and stored_as_float:
        raise exc.BackendUnsupported("pallas", unknown)
    return True


def _dtype_holds(dtype: torch.dtype, number: float) -> bool:
    """Whether an integer ``dtype`` holds the float ``number``: it is finite
    and ``min <= number < max + 1``.  For the integer dtypes that a Pallas
    kernel runs with (8 to 32 bits), these are the floats that reference
    mode's conversion takes on the CPU.  Computed from the dtype's bounds:
    ``torch.as_tensor`` does not look at the number where the caller's
    default device is a meta one."""
    info = torch.iinfo(dtype)
    return math.isfinite(number) and info.min <= number < info.max + 1


def _float_dtype_holds(dtype: torch.dtype, number: float) -> bool:
    """Whether eager's assignment takes ``number`` for a float16 or
    bfloat16 ``dtype``: a NaN, an infinity, or a number within the dtype's
    largest finite floats.  One past them raises there, however little."""
    if isinstance(number, float) and not math.isfinite(number):
        return True
    return abs(number) <= torch.finfo(dtype).max


def broadcast_value_for_store(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    value: ast.AST,
    value_arg: object,
) -> ast.AST:
    """Broadcast a store or atomic operand to its logical tile before clamping."""
    from helion._compiler.compile_environment import CompileEnvironment
    from helion._compiler.indexing_strategy import SubscriptIndexing

    target_shape = SubscriptIndexing.compute_shape(tensor, list(subscript))
    value_shape = value_arg.shape if isinstance(value_arg, torch.Tensor) else ()
    env = CompileEnvironment.current()
    if len(value_shape) != len(target_shape) or not all(
        starmap(env.known_equal, zip(value_shape, target_shape, strict=True))
    ):
        # Pallas ref assignment requires an exact shape. Broadcast to the
        # logical tile before slicing it to a clamped output ref.
        shape = state.device_function.tile_strategy.shape_str(target_shape)
        value = expr_from_string(f"jnp.broadcast_to({{value}}, {shape})", value=value)
    return value


def sliced_value_for_store(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    index_parts: list[str],
    value: ast.AST,
    *,
    ref_name: str | None = None,
) -> ast.AST:
    """Slice the store value when the Pallas ref is smaller than the tile.

    The launcher clamps each BlockSpec dimension to
    ``min(block_size, tensor.shape[d])``.  When ``block_size > dim_size``
    the kernel ref is ``dim_size``-shaped but the computed value is
    ``block_size``-shaped, so we must slice the value before storing.

    This only applies to grid-tiled dimensions that produce ``:`` in the
    generated Pallas index.  Dimensions indexed via ``pl.ds()`` are padded
    instead of clamped, so they must keep their full block-size value.

    Pipeline and fori_loop DMA scratch stores are exempt: their destination is
    a block-sized VMEM scratch (not a clamped ref), so the value stays
    block-shaped and the writeback/host unpad clamps the extent instead (see
    ``_build_dma_slices`` and ``_record_loop_pad``).

    Normal stores pass their resolved ref name so symbolic dimensions use
    the indexed ref's static JAX shape without loading its contents.
    """
    if _tensor_routed_to_dma_scratch(state, tensor):
        return value

    clamps = _clamped_dims(state, tensor, subscript, index_parts, ref_name)
    slices = [":" if clamp is None else f":{clamp[0]}" for clamp in clamps]
    if all(part == ":" for part in slices):
        return value
    return expr_from_string(
        f"{{value}}[{', '.join(slices)}]",
        value=value,
    )


def _padded_value_for_load(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    index_parts: list[str],
    value: ast.AST,
    *,
    ref_name: str,
) -> ast.AST:
    """Zero-pad loads from clamped refs (see ``_clamped_dims``) to block
    shape, so they compose with block-shaped values and OOB positions read 0.

    Exempt: scratch-routed tensors (pipeline/fori DMA scratches are
    block-sized, not clamped) and size-1 dims (they broadcast; zero-padding
    would break that).
    """
    name = _host_tensor_arg_name(state, tensor)
    if name is None:
        # A tensor produced by an enclosing device region is already a local
        # VMEM value. It has no host BlockSpec whose extent could be clamped.
        return value
    if _find_dma_scratch_loop(state, name)[0] is not None:
        return value

    clamps = _clamped_dims(state, tensor, subscript, index_parts, ref_name)
    pads = []
    for clamp in clamps:
        if clamp is None:
            pads.append("(0, 0)")
        elif isinstance(clamp[0], int):
            padding = 0 if clamp[0] <= 1 else clamp[1] - clamp[0]
            pads.append(f"(0, {padding})")
        else:
            # Ref metadata is static inside each Pallas trace, even when the
            # authored tensor extent was symbolic. Keep singleton broadcasts
            # intact when one generated program is called with a size-1 ref.
            extent = clamp[0]
            pads.append(f"(0, 0 if {extent} <= 1 else {clamp[1]} - {extent})")
    if all(p == "(0, 0)" for p in pads):
        return value

    return expr_from_string(
        f"jnp.pad({{value}}, ({', '.join(pads)},))",
        value=value,
    )


def _tile_needs_mask(
    state: CodegenState,
    block_id: int,
    tensor: torch.Tensor,
    tensor_dim: int,
) -> bool:
    """Return True when a TilePattern dimension needs load-time masking.

    A mask is needed when the tile loop's iteration range does not cover the
    full tensor dimension — i.e. the loop end differs from the tensor's
    symbolic size at *tensor_dim*.  This includes data-dependent bounds and
    constexpr sub-ranges.
    """
    loops = state.codegen.active_device_loops.get(block_id)
    if not loops:
        return False
    info = loops[-1].block_id_to_info.get(block_id)
    if info is None:
        return False
    dim_size = tensor.shape[tensor_dim]
    if not info.is_end_matching(dim_size):
        return True
    return info.begin_expr is not None and info.begin_expr != 0


def _can_tile_dimension(state: CodegenState, tensor_dim: int) -> bool:
    assert state.fx_node is not None
    tensor_arg_node = state.fx_node.args[0]  # 0th argument to load/store is the tensor
    assert isinstance(tensor_arg_node, torch.fx.Node)

    tensor_val = tensor_arg_node.meta.get("val")
    assert isinstance(tensor_val, torch.Tensor)

    dim_tilings = state.device_function.pallas_tensor_dim_tilings.get(id(tensor_val))
    if dim_tilings is None:
        return False
    assert isinstance(dim_tilings, list)
    assert tensor_dim < len(dim_tilings)
    from helion._compiler.pallas.plan_tiling import DimensionTiling

    assert isinstance(dim_tilings[tensor_dim], DimensionTiling)
    return dim_tilings[tensor_dim].can_tile


def write_index_str(
    parts: list[str],
    subscript: list[object] | tuple[object, ...],
    tensor: torch.Tensor,
    name: str,
) -> str:
    """Use the same coordinates for stores and both halves of an atomic."""
    for dim, entry in enumerate(index for index in subscript if index is not None):
        if isinstance(entry, torch.Tensor) and entry.ndim == 0 and parts[dim] != "0":
            parts[dim] = scalar_tensor_offset(
                parts[dim], entry, scalar_extent(tensor, name, dim)
            )
    return ", ".join(parts)


def index_str(
    state: CodegenState,
    subscript: list[object] | tuple[object, ...],
    tensor: torch.Tensor,
) -> tuple[str, list[int]]:
    parts, none_dims = index_parts(state, subscript, tensor)
    name = vmem_name(state, state.device_function.pallas_tensor_ref_name(tensor))
    return write_index_str(parts, subscript, tensor, name), none_dims


def index_parts(
    state: CodegenState,
    subscript: list[object] | tuple[object, ...],
    tensor: torch.Tensor,
    *,
    indexing_patterns: list[object] | None = None,
    ast_subscripts: list[ast.AST] | None = None,
    pipeline_scalar_indices_local: bool = True,
    tensor_indices_are_scalars: bool = False,
    raw_hbm_ref: bool = False,
    tensor_name: str | None = None,
) -> tuple[list[str], list[int]]:
    """Build a JAX/Pallas index string from a Helion subscript list.

    Uses ``pl.ds(offset, block_size)`` only for dimensions inside a looped
    reduction (``DeviceLoopState``).  Grid dimensions and persistent
    reduction dimensions use ``...`` — Pallas BlockSpecs in the launcher
    handle the grid-level tiling.

    For ``EmitPipelineLoopState`` or ``ForiLoopState``, pipeline-tiled
    dimensions also use ``...`` since the pipeline handles that tiling
    (via BlockSpecs or DMA copies respectively).

    Also returns the dims of the loaded value that the ``None`` entries
    make, in order, so the caller can apply ``jnp.expand_dims`` after
    loading.  They are dims of the value, not positions in the subscript:
    an entry that selects one element makes no dim ahead of a ``None``.
    """
    if not subscript:
        return ["..."], []

    # Check if we're inside an emit_pipeline or fori_loop that pipelines
    # this specific tensor.  Both loop types take a per-tensor decision:
    # only tensors present in the loop's _tensor_to_dma_scratch mapping were
    # routed through the inner DMA / Buffered BlockSpec.  Others stay on
    # their outer BlockSpec and fall through to pl.ds().
    if tensor_name is None:
        tensor_name = state.codegen.device_function.tensor_arg(tensor).name
    in_pipeline = False
    pipeline_block_ids: set[int] = set()
    for loop, _ref in _iter_dma_scratch_loops(state, tensor_name):
        in_pipeline = True
        pipeline_block_ids.update(loop.block_ids)

    # Use pre-computed indexing patterns from plan_tiling analysis
    if indexing_patterns is None:
        indexing_patterns = _get_indexing_patterns(state, tensor)

    # Build parts using the pre-computed patterns
    parts: list[str] = []
    none_dims: list[int] = []
    out_pos = 0
    tensor_dim = 0

    for i, (idx, pattern) in enumerate(zip(subscript, indexing_patterns, strict=True)):
        if idx is None:
            none_dims.append(out_pos)
            out_pos += 1
            continue

        from .plan_tiling import GRID_SCALAR_INDEX_DIMS

        grid_scalar_dims = (
            state.fx_node.meta.get(GRID_SCALAR_INDEX_DIMS, ())
            if state.fx_node is not None
            else ()
        )
        if tensor_dim in grid_scalar_dims:
            # The BlockSpec index map has already selected this panel.
            index_code = "0"
        else:
            # Generate code based on the pattern type
            index_code = _generated_index_code(
                pattern,
                idx,
                state,
                tensor,
                i,
                tensor_dim,
                in_pipeline,
                pipeline_block_ids,
                ast_subscripts,
                pipeline_scalar_indices_local,
                tensor_indices_are_scalars,
                raw_hbm_ref,
            )
        value_dims = pattern_value_dims(pattern)
        if value_dims == 0 and index_code != "0":
            index_code = root_grid_index(state, tensor, tensor_dim, idx, index_code)
        parts.append(index_code)

        # A ``None`` is a dim of the value, not a position of the subscript:
        # an entry that selects one element makes no dim ahead of it.
        out_pos += value_dims
        tensor_dim += 1

    return parts, none_dims


def _get_indexing_patterns(state: CodegenState, tensor: torch.Tensor) -> list[object]:
    assert state.fx_node is not None
    assert hasattr(state.fx_node, "meta")
    patterns = state.fx_node.meta.get("indexing_patterns")
    assert patterns is not None, f"No indexing patterns found for node {state.fx_node}"
    return patterns


def _arbitrary_index_pattern_code(
    pattern: object,
    idx: object,
    state: CodegenState,
    subscript_index: int,
    in_pipeline: bool,
    ast_subscripts: list[ast.AST] | None,
    pipeline_scalar_indices_local: bool,
) -> str:
    from helion._utils import is_scalar_index

    if in_pipeline and pipeline_scalar_indices_local and is_scalar_index(idx):
        return "0"
    if isinstance(idx, int):
        return str(idx)
    return _index_expr_from_ast(state, subscript_index, ast_subscripts)


def _scalar_index_code(
    state: CodegenState,
    idx: torch.Tensor,
    subscript_index: int,
    ast_subscripts: list[ast.AST] | None,
) -> str:
    if idx not in HostFunction.current().tensor_to_origin:
        return _index_expr_from_ast(state, subscript_index, ast_subscripts)
    scalar_arg = state.device_function.tensor_arg(idx)
    if is_integer_dtype(idx.dtype) and idx.dtype.itemsize < 4:
        # Mosaic can extract only a 32-bit scalar from the one-element
        # input vector. Widen the vector before indexing it.
        widened = expr_from_string(
            f"lax.convert_element_type({scalar_arg.name}[...], jnp.int32)[0]"
        )
        return state.codegen.lift(widened, dce=True, prefix="offset").id
    return f"{scalar_arg.name}[0]"


def _generated_index_code(
    pattern: object,
    idx: object,
    state: CodegenState,
    tensor: torch.Tensor,
    subscript_index: int,
    tensor_dim: int,
    in_pipeline: bool,
    pipeline_block_ids: set[int],
    ast_subscripts: list[ast.AST] | None,
    pipeline_scalar_indices_local: bool,
    tensor_indices_are_scalars: bool,
    raw_hbm_ref: bool,
) -> str:
    """Generate index code based on the indexing pattern."""
    from helion._compiler.pallas.plan_tiling import ArbitraryIndexPattern
    from helion._compiler.pallas.plan_tiling import ArbitrarySlicePattern
    from helion._compiler.pallas.plan_tiling import ContiguousRangeIndexPattern
    from helion._compiler.pallas.plan_tiling import TensorIndexPattern
    from helion._compiler.pallas.plan_tiling import TileBeginWithOffsetPattern
    from helion._compiler.pallas.plan_tiling import TileIndexWithOffsetPattern
    from helion._compiler.pallas.plan_tiling import TilePattern

    if isinstance(pattern, TilePattern):
        return _tile_pattern_code(
            pattern,
            idx,
            state,
            tensor,
            tensor_dim,
            in_pipeline,
            pipeline_block_ids,
            raw_hbm_ref,
        )

    if isinstance(pattern, TileIndexWithOffsetPattern):
        return _tile_index_with_offset_pattern_code(
            pattern, state, tensor, tensor_dim, in_pipeline, pipeline_block_ids
        )

    if isinstance(pattern, TileBeginWithOffsetPattern):
        # Both inner schedulers stage a single panel for a scalar root
        # grid, even when a computed origin prevented outer tiling.
        env = CompileEnvironment.current()
        if (
            in_pipeline
            and pipeline_scalar_indices_local
            and pattern.block_id in env.config_spec.literal_root_grid_steps
        ):
            return "0"
        return _tile_begin_with_offset_pattern_code(
            pattern,
            state,
            subscript_index,
            tensor_dim,
            in_pipeline,
            pipeline_block_ids,
            ast_subscripts,
            raw_hbm_ref,
        )

    if isinstance(pattern, ArbitrarySlicePattern):
        return _slice_code(idx, pattern, state, tensor, tensor_dim)

    if isinstance(pattern, ArbitraryIndexPattern):
        return _arbitrary_index_pattern_code(
            pattern,
            idx,
            state,
            subscript_index,
            in_pipeline,
            ast_subscripts,
            pipeline_scalar_indices_local,
        )

    if isinstance(pattern, ContiguousRangeIndexPattern):
        if in_pipeline:
            return ":"
        if not raw_hbm_ref:
            raise RuntimeError(
                "a contiguous dynamic range must address its raw HBM source"
            )
        index = _index_expr_from_ast(state, subscript_index, ast_subscripts)
        return (
            f"pl.ds(pl.multiple_of({index}[0], {pattern.alignment}), {pattern.length})"
        )

    if isinstance(pattern, TensorIndexPattern):
        # A surrounding DMA loop has already selected this scalar-addressed
        # HBM window. Index the staged VMEM window at its local scalar slot
        # instead of applying the global scalar address a second time.
        if in_pipeline and pipeline_scalar_indices_local and pattern.index_ndim == 0:
            return "0"
        if tensor_indices_are_scalars:
            return _index_expr_from_ast(state, subscript_index, ast_subscripts)
        if pattern.index_ndim == 0:
            assert isinstance(idx, torch.Tensor)
            return _scalar_index_code(state, idx, subscript_index, ast_subscripts)
        from helion._compiler.pallas.tensorcore_plan import TENSORCORE_PLAN_META
        from helion._compiler.pallas.tensorcore_plan import TensorCorePlan

        assert state.fx_node is not None
        plan = state.fx_node.meta.get(TENSORCORE_PLAN_META)
        assert (
            isinstance(plan, TensorCorePlan)
            and subscript_index in plan.indirect_positions
        ), "TensorCore plan does not handle a tensor-valued index"
        # The plan consumes the tensor index, so ordinary indexing must expose
        # the full tensor axis instead of applying the index a second time.
        return ":"

    raise RuntimeError(
        f"Unhandled indexing pattern type: {type(pattern).__name__}. "
        f"Pattern: {pattern}, idx: {idx}, subscript_index: {subscript_index}. "
        f"All indexing patterns should be handled by the tiling analysis system."
    )


def _tile_pattern_code(
    pattern: object,
    idx: object,
    state: CodegenState,
    tensor: torch.Tensor,
    tensor_dim: int,
    in_pipeline: bool,
    pipeline_block_ids: set[int],
    raw_hbm_ref: bool,
) -> str:
    from helion._compiler.pallas.plan_tiling import TilePattern
    from helion._compiler.tile_strategy import DeviceLoopState
    from helion._compiler.tile_strategy import EmitPipelineLoopState
    from helion._compiler.tile_strategy import ForiLoopState

    assert isinstance(pattern, TilePattern)

    block_id = pattern.block_id

    # Raw HBM refs have no surrounding BlockSpec to apply the grid tile.
    # Address the global HBM slice explicitly instead of using the local ':'.
    if raw_hbm_ref:
        return _ds_expr(state, block_id, tensor=tensor, tensor_dim=tensor_dim)

    # Pipeline-tiled dims are already sliced by emit_pipeline / fori_loop's
    # BlockSpec or DMA copy, so the body should use ``:`` regardless of
    # whether the planner marked the dim as tileable.
    # TODO(yifeixu): the long-term fix is making ``can_tile`` per-loop-scope
    # instead of per-tensor-dim so the planner doesn't mark this dim
    # untileable in pipeline mode in the first place.
    if in_pipeline:
        return ":"

    can_tile = _can_tile_dimension(state, tensor_dim)
    if not can_tile:
        return _ds_expr(state, block_id, tensor=tensor, tensor_dim=tensor_dim)

    # Non-pipelined inner-loop tensors: a pipeline/fori loop exists over
    # this block_id but this specific tensor was left on its outer
    # BlockSpec, so the kernel must slice it in VMEM with pl.ds().
    loops = state.codegen.active_device_loops.get(block_id)
    if loops and any(
        isinstance(loop, (DeviceLoopState, EmitPipelineLoopState, ForiLoopState))
        for loop in loops
    ):
        return _ds_expr(state, block_id, tensor=tensor, tensor_dim=tensor_dim)

    # The launcher handles partial root BlockSpecs in interpret mode.
    return ":"


def _tile_index_with_offset_pattern_code(
    pattern: object,
    state: CodegenState,
    tensor: torch.Tensor,
    tensor_dim: int,
    in_pipeline: bool,
    pipeline_block_ids: set[int],
) -> str:
    from helion._compiler.pallas.plan_tiling import TileIndexWithOffsetPattern

    assert isinstance(pattern, TileIndexWithOffsetPattern)

    block_id = pattern.block_id
    offset_str = state.device_function.literal_expr(pattern.offset)
    return _ds_expr(state, block_id, offset_str, tensor=tensor, tensor_dim=tensor_dim)


def _tile_begin_with_offset_pattern_code(
    pattern: object,
    state: CodegenState,
    subscript_index: int,
    tensor_dim: int,
    in_pipeline: bool,
    pipeline_block_ids: set[int],
    ast_subscripts: list[ast.AST] | None,
    raw_hbm_ref: bool,
) -> str:
    from helion._compiler.pallas.plan_tiling import TileBeginWithOffsetPattern
    from helion._compiler.tile_strategy import DeviceLoopState
    from helion._compiler.tile_strategy import EmitPipelineLoopState
    from helion._compiler.tile_strategy import ForiLoopState

    assert isinstance(pattern, TileBeginWithOffsetPattern)

    block_id = pattern.block_id
    offset_str = state.device_function.literal_expr(pattern.offset)

    if raw_hbm_ref:
        offset = state.codegen.offset_var(block_id)
        if pattern.offset != 0:
            offset = f"{offset} + {offset_str}"
        return offset

    if in_pipeline and block_id in pipeline_block_ids:
        return offset_str

    can_tile = _can_tile_dimension(state, tensor_dim)

    if not can_tile:
        return _index_expr_from_ast(state, subscript_index, ast_subscripts)

    assert isinstance(pattern.offset, int)

    loops = state.codegen.active_device_loops.get(block_id)
    if loops and any(
        isinstance(loop, (DeviceLoopState, EmitPipelineLoopState, ForiLoopState))
        for loop in loops
    ):
        offset = state.codegen.offset_var(block_id)
        if pattern.offset != 0:
            offset = f"{offset} + {pattern.offset}"
        return offset

    return f"{pattern.offset}"


def _index_expr_from_ast(
    state: CodegenState,
    subscript_index: int,
    ast_subscripts: list[ast.AST] | None = None,
) -> str:
    if ast_subscripts is None:
        ast_arg = state.ast_args[1]
        assert isinstance(ast_arg, list)
        ast_subscripts = ast_arg
    ast_idx = ast_subscripts[subscript_index]
    assert isinstance(ast_idx, ast.AST)
    name = state.codegen.lift(ast_idx, dce=True, prefix="index")
    return name.id


def _slice_code(
    idx: object,
    pattern: object,
    state: CodegenState,
    tensor: torch.Tensor,
    tensor_dim: int,
) -> str:
    from helion._compiler.compile_environment import CompileEnvironment
    from helion._compiler.pallas.plan_tiling import ArbitrarySlicePattern
    from helion._compiler.tile_strategy import DeviceLoopState

    assert isinstance(pattern, ArbitrarySlicePattern)
    assert isinstance(idx, slice)

    if idx != slice(None):
        # Bounded contiguous slice on an untiled dim: static slice into the
        # full-width block.
        start = (
            "" if idx.start is None else state.device_function.literal_expr(idx.start)
        )
        stop = "" if idx.stop is None else state.device_function.literal_expr(idx.stop)
        return f"{start}:{stop}"

    env = CompileEnvironment.current()
    block_id = env.resolve_block_id(tensor.shape[tensor_dim])
    if block_id is not None:
        loops = state.codegen.active_device_loops.get(block_id)
        if loops and any(isinstance(loop, DeviceLoopState) for loop in loops):
            return _ds_expr(state, block_id, tensor=tensor, tensor_dim=tensor_dim)

    return ":"


def _is_compact_aligned_load(
    state: CodegenState, block_id: int, tensor: torch.Tensor | None
) -> bool:
    """True if *tensor* is a compact-tile aligned-load or exact-store tensor.

    Both get a per-tile window BlockSpec sliced at ``tile_start`` (Pallas
    double-buffers the load's prefetch and the store's write-back), so the body
    accesses the whole sliced block at local offset 0.
    """
    from helion._compiler.compile_environment import CompileEnvironment

    if tensor is None:
        return False
    plan = CompileEnvironment.current().compact_worklist_plan
    if plan is None or block_id != plan.compact_axis.block_id:
        return False
    host = state.device_function.tensor_arg(tensor).host_str()
    return any(
        p.kind in ("compact_aligned_load", "compact_exact_store") and p.arg_name == host
        for p in plan.tensor_policies
    )


def _is_ordered_aligned_load(
    state: CodegenState, block_id: int, tensor: torch.Tensor | None
) -> bool:
    """True if *tensor* is a resident ordered reduction operand.

    Resident operands get a per-range ``C``-row window keyed on
    ``range_start`` (not tile_start), so the fori body reads at the LOCAL
    ordered-tile offset ``offset - range_start`` rather than the absolute offset.
    """
    from helion._compiler.compile_environment import CompileEnvironment

    if tensor is None:
        return False
    plan = CompileEnvironment.current().compact_worklist_plan
    if plan is None or plan.ordered_axis is None:
        return False
    if block_id != plan.ordered_axis.block_id:
        return False
    # Only active resident ordered operands read the resident window at the local
    # (offset - range_start) offset.  Consume the cached ResidentCacheDecision
    # the loop router also uses; inactive means the ordered loop streams and no
    # resident window exists.
    decision = CompileEnvironment.current().compact_worklist_resident_cache_decision
    if decision is None or not decision.active:
        return False
    host = state.device_function.tensor_arg(tensor).host_str()
    return host in decision.resident_operands


def _ds_expr(
    state: CodegenState,
    block_id: int,
    tile_offset: str = "",
    *,
    tensor: torch.Tensor | None = None,
    tensor_dim: int | None = None,
) -> str:
    """Return a ``pl.ds(offset, block_size)`` expression for *block_id*, offset by *tile_offset*.

    When *tensor* and *tensor_dim* are provided, records the dimension in
    ``pallas_pad_info`` so the launcher can zero-pad non-divisible dims.
    """
    offset = state.codegen.offset_var(block_id)
    if tile_offset:
        offset = f"{offset} + {tile_offset}"
    block_size = state.device_function.block_size_var(block_id)
    if block_size is None:
        return ":"
    # compact_aligned_load: the tensor is a per-tile sliced BlockSpec block (the
    # launcher slices it to one tile at tile_start, so Pallas
    # double-buffers it across work items).  The body therefore reads the whole
    # sliced block at local offset 0, not the absolute tile_start.
    if not tile_offset and _is_compact_aligned_load(state, block_id, tensor):
        return f"pl.ds(0, {block_size})"
    # Resident ordered operand: C-row window at range_start, so read
    # at the LOCAL offset within the window (absolute offset - range_start).
    if not tile_offset and _is_ordered_aligned_load(state, block_id, tensor):
        from helion._compiler.compile_environment import CompileEnvironment
        from helion._compiler.pallas.compact_worklist import metadata_ref_for_field

        env = CompileEnvironment.current()
        plan = env.compact_worklist_plan
        assert plan is not None
        decision = env.compact_worklist_resident_cache_decision
        assert decision is not None
        assert decision.resident_key_fields == ("range_start",)
        begin_ref = f"{metadata_ref_for_field(plan, 'range_start')}[_wid]"
        return f"pl.ds(({offset}) - ({begin_ref}), {block_size})"
    if tensor is not None and tensor_dim is not None:
        from helion.language.memory_ops import _record_pad_info

        extra_pad = _loop_begin_extra_pad(block_id, state)
        _record_pad_info(state, tensor, tensor_dim, block_id, extra_pad)

        # Skip when tile_offset is set (e.g. offset + 64) — the shift
        # means the full expression may not be a multiple of block_size.
        if not tile_offset:
            alignment = _loop_offset_alignment(block_id, state)
            if alignment is not None:
                # Workaround for JAX <= 0.10.0 where AssumeMultipleOp
                # short-circuits divisibility analysis (fixed in
                # jax-ml/jax@33c38f50b): only apply when alignment meets
                # Mosaic's requirement, otherwise the hint could replace
                # a stronger proof Mosaic already has.
                from helion._compiler.compile_environment import CompileEnvironment
                from helion._compiler.pallas.backend import PallasBackend

                backend = CompileEnvironment.current().backend
                assert isinstance(backend, PallasBackend)
                dim_from_end = tensor.ndim - 1 - tensor_dim
                bitwidth = tensor.dtype.itemsize * 8
                required = backend._get_pallas_required_alignment(
                    dim_from_end, tensor.ndim, bitwidth
                )
                if alignment % required == 0:
                    offset = f"pl.multiple_of({offset}, {alignment})"

    return f"pl.ds({offset}, {block_size})"


def _loop_begin_extra_pad(block_id: int, state: CodegenState) -> int:
    """Return extra padding needed for a non-zero loop begin.

    A ``pl.ds(offset, block_size)`` read starting at a non-zero begin can
    overshoot the tensor boundary by up to ``begin % block_size`` elements
    beyond what ``(-N) % block_size`` accounts for.  Returns 0 when the
    loop starts at 0, ``begin % block_size`` for a provably constant begin,
    or ``block_size - 1`` for a data-dependent begin.
    """
    bs_value = state.device_function.resolved_block_size(block_id)
    if not isinstance(bs_value, int):
        return 0

    loops = state.codegen.active_device_loops.get(block_id)
    if not loops:
        return 0

    info = loops[-1].block_id_to_info.get(block_id)
    if info is None:
        return 0

    begin = info.begin_expr
    if begin is None:
        name = info.begin_var_name
        if name is None:
            return 0
        if name.isdigit():
            return int(name) % bs_value
        alignment = loop_begin_alignment(name, state)
        if alignment is not None and alignment % bs_value == 0:
            return 0
        return bs_value - 1
    if isinstance(begin, (int, sympy.Integer)):
        return int(begin) % bs_value

    return bs_value - 1


def loop_begin_alignment(begin_expr: str, state: CodegenState) -> int | None:
    """Return a proven divisor of ``begin_expr``, or ``None``.

    A nested-tile inner loop's begin is its outer loop's ``offset_var``, which is
    a multiple of the outer block size when that outer loop begins at 0 — so it
    needs no extra pad. Returns that block size in that case.
    """
    for block_id, loops in state.codegen.active_device_loops.items():
        if not loops:
            continue
        if state.codegen.offset_var(block_id) != begin_expr:
            continue
        info = loops[-1].block_id_to_info.get(block_id)
        # Only sound when the outer loop begins at 0, so the offset is a clean
        # multiple of the outer block size. A fori_loop or emit_pipeline outer
        # loop carries its literal begin in begin_var_name, not begin_expr.
        if info is None or not (
            info.begin_expr in (0, sympy.Integer(0))
            or (info.begin_expr is None and info.begin_var_name == "0")
        ):
            return None
        outer_bs = state.device_function.resolved_block_size(block_id)
        return outer_bs if isinstance(outer_bs, int) else None
    return None


def _loop_offset_alignment(
    block_id: int,
    state: CodegenState,
) -> int | None:
    """Return the proven alignment of a loop's offset for ``block_id``, or ``None``.

    A loop with step ``block_size`` produces offsets ``begin + i * block_size``.
    An aligned jagged window proves only its recorded sublane alignment. For any
    other loop, every offset is block-aligned iff its begin is block-aligned.
    Return the strongest proven integer alignment, or ``None`` when a runtime
    begin has no such proof.
    """
    bs_value = state.device_function.resolved_block_size(block_id)
    if not isinstance(bs_value, int):
        return None

    # A recorded window overrides the block-alignment argument below: its
    # offsets step from a rounded-down begin, so only the sublane is proven.
    if block_id in state.device_function.aligned_tiles:
        return state.device_function.proven_sublane_alignment(block_id)

    # Without a recorded window alignment, prove block alignment from the
    # active loop's begin. A block with no active device loop is a grid dim:
    # its offset is program_id times the block size, so block alignment holds
    # without a proof.
    loops = state.codegen.active_device_loops.get(block_id)
    if loops:
        info = loops[-1].block_id_to_info.get(block_id)
        if info is None or info.begin_expr is None:
            return None
        begin = info.begin_expr
        if not isinstance(begin, (int, sympy.Integer)):
            return None  # symbolic begin — can't prove alignment
        if int(begin) % bs_value != 0:
            return None

    return bs_value


def vmem_name(state: CodegenState, name: str) -> str:
    """Remap a tensor name to its VMEM ref name when inside emit_pipeline or fori_loop."""
    from helion._compiler.tile_strategy import ForiLoopState

    loop, ref = _find_dma_scratch_loop(state, name)
    if isinstance(loop, ForiLoopState) and name in loop._prefetched_load_tensors:
        return f"{ref}.at[{loop.loop_var_name} % 2]"
    return ref


def _memory_op_fori_binding(
    state: CodegenState,
) -> tuple[ForiLoopState, DmaResources] | None:
    from helion._compiler.tile_strategy import ForiLoopState

    node = state.fx_node
    if node is None:
        return None
    seen: set[int] = set()
    for loops in state.codegen.active_device_loops.values():
        for loop in reversed(loops):
            if id(loop) in seen or not isinstance(loop, ForiLoopState):
                continue
            seen.add(id(loop))
            binding = loop._memory_op_to_dma_scratch.get(node)
            if binding is not None:
                return loop, binding
    return None


def memory_op_dma_scratch(state: CodegenState) -> str | None:
    """Return this memory operation's scheduler-owned VMEM stage, if any."""
    found = _memory_op_fori_binding(state)
    if found is not None:
        loop, resources = found
        stage = (
            None
            if resources.buffer_count == 1
            else f"{loop.loop_var_name} % {resources.buffer_count}"
        )
        return resources.scratch_ref(stage)
    resources = grid_memory_op_dma_binding(state)
    return resources.scratch if resources is not None else None


def fori_memory_op_dma_binding(state: CodegenState) -> DmaResources | None:
    """Return a fori-owned single-stage DMA binding for immediate use."""
    found = _memory_op_fori_binding(state)
    if found is None:
        return None
    _loop, resources = found
    if resources.buffer_count != 1:
        return None
    return resources


def grid_memory_op_dma_binding(state: CodegenState) -> DmaResources | None:
    """Return this root-grid memory operation's DMA resources."""
    node = state.fx_node
    if node is None:
        return None
    return state.device_function.pallas_grid_dma_bindings.get(node)
