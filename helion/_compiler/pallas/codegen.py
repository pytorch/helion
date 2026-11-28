"""Pallas indexing codegen helpers."""

from __future__ import annotations

import ast
from itertools import starmap
from typing import TYPE_CHECKING

import sympy
import torch

from helion._compiler.ast_extension import expr_from_string
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.host_function import HostFunction
from helion._compiler.pallas.dma import DmaTransfer
from helion._compiler.pallas.dma import allocate_dma_resources
from helion._compiler.pallas.dma import async_copy_statements
from helion._compiler.pallas.vmem_scalar_load import classify_vmem_scalar_load
from helion._compiler.pallas.vmem_scalar_load import emit_vmem_scalar_load
from helion._compiler.variable_origin import TileEndOrigin

if TYPE_CHECKING:
    from collections.abc import Iterator

    from torch.fx.node import Node

    from helion._compiler.aten_lowering import LoweringContext
    from helion._compiler.inductor_lowering import CodegenState
    from helion._compiler.pallas.dma import DmaResources
    from helion._compiler.tile_strategy import DeviceLoopOrGridState
    from helion._compiler.tile_strategy import ForiLoopState


def trailing_unit_dims(state: CodegenState, tensor: torch.Tensor) -> int:
    """Return trailing size-1 alignment dims added to *tensor* (0, 1, or 2)."""
    return state.device_function.pallas_tensor_trailing_unit_dims.get(id(tensor), 0)


def squeeze_trailing_unit_dims(value: ast.AST, count: int) -> ast.AST:
    """Drop *count* trailing singleton alignment dims after loading from a ref."""
    if count <= 0:
        return value
    if count == 1:
        return expr_from_string("jnp.squeeze({value}, axis=-1)", value=value)
    axes = tuple(range(-count, 0))
    return expr_from_string(f"jnp.squeeze({{value}}, axis={axes!r})", value=value)


def expand_trailing_unit_dims(value: ast.AST, count: int) -> ast.AST:
    """Append *count* trailing singleton alignment dims before storing to a ref."""
    if count <= 0:
        return value
    if count == 1:
        return expr_from_string("jnp.expand_dims({value}, axis=-1)", value=value)
    axes = tuple(range(-count, 0))
    return expr_from_string(f"jnp.expand_dims({{value}}, axis={axes!r})", value=value)


def _host_tensor_arg_name(state: CodegenState, tensor: torch.Tensor) -> str | None:
    """Return the Pallas argument name for a host-backed tensor."""
    from helion._compiler.host_function import HostFunction

    if tensor not in HostFunction.current().tensor_to_origin:
        return None
    return state.device_function.tensor_arg(tensor).name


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
        return expr_from_string(f"{dma_ref}[...]")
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
    trailing = trailing_unit_dims(state, tensor)
    scalar_load = (
        None
        if trailing > 0
        else classify_vmem_scalar_load(state, tensor, parts, patterns)
    )
    if scalar_load is None:
        result = expr_from_string(f"{active_name}[{', '.join(parts)}]")
        result = squeeze_trailing_unit_dims(result, trailing)
        result = _padded_value_for_load(
            state, tensor, subscript, parts, result, ref_name=active_name
        )
    else:
        result = emit_vmem_scalar_load(tensor, active_name, parts, scalar_load)
    mask_expr = _load_mask_expr(state, subscript, tensor)
    if mask_expr is not None:
        result = expr_from_string(
            "{result} * ({mask})", result=result, mask=expr_from_string(mask_expr)
        )
    for dim in none_dims:
        result = expr_from_string(
            f"jnp.expand_dims({{result}}, axis={dim})", result=result
        )
    return result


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
    mask_expr = _load_mask_expr(state, subscript, tensor)
    if mask_expr is not None:
        result = expr_from_string(
            "{result} * ({mask})", result=result, mask=expr_from_string(mask_expr)
        )
    for dim in none_dims:
        result = expr_from_string(
            f"jnp.expand_dims({{result}}, axis={dim})", result=result
        )
    return result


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


def _load_mask_expr(
    state: CodegenState,
    subscript: list[object],
    tensor: torch.Tensor,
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
    """
    from helion._compiler.compile_environment import CompileEnvironment
    from helion._compiler.pallas.ordered_carry import unowned_rows_never_stored
    from helion._compiler.pallas.plan_tiling import ArbitraryIndexPattern
    from helion._compiler.pallas.plan_tiling import TileBeginWithOffsetPattern
    from helion._compiler.pallas.plan_tiling import TileIndexWithOffsetPattern
    from helion._compiler.pallas.plan_tiling import TilePattern

    assert state.fx_node is not None
    output_val = state.fx_node.meta.get("val")
    if not isinstance(output_val, torch.Tensor):
        return None

    indexing_patterns = _get_indexing_patterns(state, tensor)
    env = CompileEnvironment.current()
    output_sizes = [*output_val.size()]
    # Dims whose mask has been deferred to a downstream ``_mask_to`` by
    # ``defer_pallas_load_masks`` -- masked later in the consumer layout instead.
    deferred = state.fx_node.meta.get("pallas_deferred_mask_block_ids") or frozenset()
    mask_exprs: list[str] = []
    dtype_str: str | None = None
    out_dim = 0
    tensor_dim = 0

    squeezing_patterns = (
        ArbitraryIndexPattern,
        TileIndexWithOffsetPattern,
        TileBeginWithOffsetPattern,
    )

    for idx, pattern in zip(subscript, indexing_patterns, strict=True):
        if idx is None:
            out_dim += 1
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
            ):
                mask_var = state.codegen.mask_var(block_id)
                if mask_var is not None:
                    if dtype_str is None:
                        dtype_str = env.backend.dtype_str(tensor.dtype)
                    if env.is_jagged_tile(block_id):
                        mask_shape = env.jagged_tile_mask_shapes[block_id]
                        expand = state.tile_strategy.jagged_tile_expand_str(
                            mask_shape, output_sizes
                        )
                    else:
                        expand = state.tile_strategy.expand_str(output_sizes, out_dim)
                    expr = f"({mask_var}.astype({dtype_str}){expand})"
                    mask_exprs.append(expr)

        # TODO(dunfanlu): Do other patterns beside TilePattern require masking?

        if not isinstance(pattern, squeezing_patterns):
            out_dim += 1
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

    TODO: this returns the *first* matching active loop, which is wrong
    when nested fori_loops scratch-route the *same* tensor at multiple levels --
    a body access should resolve to the innermost (current) loop's scratch, not
    the first.  It silently miscompiles e.g.::

        for tile_m in hl.tile(m):
            out[tile_m, :] = x[tile_m, :] + 1.0
            for tile_n in hl.tile(n):
                out[tile_m, tile_n] = out[tile_m, tile_n] + 2.0

    where the inner RMW's load/store bind to the outer loop's scratch while its
    DMA uses the inner loop's scratch, producing wrong results with no error.
    This can be fixed by resolving against the current loop instead of first-match.
    """
    return next(_iter_dma_scratch_loops(state, name), (None, name))


def _tensor_routed_to_fori_scratch(state: CodegenState, tensor: torch.Tensor) -> bool:
    """True if ``tensor``'s store destination ref is a fori_loop DMA scratch."""
    from helion._compiler.tile_strategy import ForiLoopState

    name = _host_tensor_arg_name(state, tensor)
    if name is None:
        return False
    loop, _ref = _find_dma_scratch_loop(state, name)
    return isinstance(loop, ForiLoopState)


def _clamped_dims(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object] | tuple[object, ...],
    index_parts: list[str],
) -> list[tuple[int | torch.SymInt, int] | None]:
    """Per consumed tensor dim: ``(dim_size, block_size)`` where the launcher's
    BlockSpec clamp makes the kernel ref smaller than the tile, else ``None``.

    The launcher clamps each BlockSpec dimension to
    ``min(block_size, tensor.shape[d])``.  Only grid-tiled dimensions that
    produce ``:`` in the generated Pallas index are affected; dimensions
    indexed via ``pl.ds()`` are ds-padded instead of clamped.

    A symbolic extent may be clamped by the launcher at each call. Loads and
    stores resolve that extent from the actual indexed ref's shape.
    """
    from helion._compiler.compile_environment import CompileEnvironment
    from helion._compiler.pallas.plan_tiling import ArbitraryIndexPattern
    from helion._compiler.pallas.plan_tiling import TileBeginWithOffsetPattern
    from helion._compiler.pallas.plan_tiling import TileIndexWithOffsetPattern
    from helion._compiler.pallas.plan_tiling import TilePattern

    assert state.fx_node is not None
    patterns = state.fx_node.meta.get("indexing_patterns")
    if patterns is None:
        return []

    # Patterns that consume a tensor dim without it surviving into the value's
    # shape (a scalar/offset index squeezes that dim) get no clamp entry -- the
    # value has no such dimension to slice or pad.
    squeezing_patterns = (
        ArbitraryIndexPattern,
        TileIndexWithOffsetPattern,
        TileBeginWithOffsetPattern,
    )

    env = CompileEnvironment.current()
    clamps: list[tuple[int | torch.SymInt, int] | None] = []
    tensor_dim = 0
    index_part_idx = 0

    for idx, pattern in zip(subscript, patterns, strict=True):
        if idx is None:
            continue

        index_part = index_parts[index_part_idx]
        index_part_idx += 1
        if isinstance(pattern, squeezing_patterns):
            tensor_dim += 1
            continue

        clamp = None
        if isinstance(pattern, TilePattern) and index_part == ":":
            block_size = env.block_sizes[pattern.block_id].from_config(state.config)
            dim_size = tensor.shape[tensor_dim]
            if isinstance(block_size, int) and (
                isinstance(dim_size, torch.SymInt) or dim_size < block_size
            ):
                clamp = (dim_size, block_size)

        clamps.append(clamp)
        tensor_dim += 1

    return clamps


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

    fori_loop-scratch stores are exempt: their destination is a block-sized
    VMEM scratch (not a clamped ref), so the value stays block-shaped and the
    writeback DMA clamps the extent instead (see ``_build_dma_slices``).

    Normal stores pass their resolved ref name so symbolic dimensions use
    the indexed ref's static JAX shape without loading its contents.
    """
    if _tensor_routed_to_fori_scratch(state, tensor):
        return value

    clamps = _clamped_dims(state, tensor, subscript, index_parts)
    slices = []
    for dim, clamp in enumerate(clamps):
        if clamp is None:
            slices.append(":")
        elif isinstance(clamp[0], int):
            slices.append(f":{clamp[0]}")
        elif ref_name is not None:
            index = ", ".join(index_parts)
            slices.append(f":{ref_name}.at[{index}].shape[{dim}]")
        else:
            slices.append(":")
    if all(part == ":" for part in slices):
        return value
    return expr_from_string(
        f"{{value}}[{', '.join(slices)}]",
        value=value,
    )


def _padded_value_for_load(
    state: CodegenState,
    tensor: torch.Tensor,
    subscript: list[object],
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

    clamps = _clamped_dims(state, tensor, subscript, index_parts)
    pads = []
    for dim, clamp in enumerate(clamps):
        if clamp is None:
            pads.append("(0, 0)")
        elif isinstance(clamp[0], int):
            padding = 0 if clamp[0] <= 1 else clamp[1] - clamp[0]
            pads.append(f"(0, {padding})")
        else:
            # Ref metadata is static inside each Pallas trace, even when the
            # authored tensor extent was symbolic. Keep singleton broadcasts
            # intact when one generated program is called with a size-1 ref.
            index = ", ".join(index_parts)
            extent = f"{ref_name}.at[{index}].shape[{dim}]"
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


def index_str(
    state: CodegenState,
    subscript: list[object] | tuple[object, ...],
    tensor: torch.Tensor,
) -> tuple[str, list[int]]:
    parts, none_dims = index_parts(state, subscript, tensor)
    return ", ".join(parts), none_dims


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

    Also returns positions of ``None`` indices so the caller can apply
    ``jnp.expand_dims`` after loading.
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
        parts.append(index_code)

        out_pos += 1
        tensor_dim += 1

    if trailing := trailing_unit_dims(state, tensor):
        parts.extend([":"] * trailing)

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
            from helion._compiler.host_function import HostFunction

            if idx not in HostFunction.current().tensor_to_origin:
                return _index_expr_from_ast(state, subscript_index, ast_subscripts)
            scalar_arg = state.device_function.tensor_arg(idx)
            return f"{scalar_arg.name}[0]"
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

    # Mosaic's CPU interpreter cannot discharge a ragged emit_pipeline DMA:
    # its partial transfer size is a JAX tracer, not a concrete shape. Native
    # TPU windows already handle their own tails; don't copy their operands.
    if not CompileEnvironment.current().settings.pallas_interpret or not any(
        isinstance(info.origin, TileEndOrigin) and info.origin.block_id == block_id
        for info in HostFunction.current().expr_to_origin.values()
    ):
        return ":"
    size = tensor.shape[tensor_dim]
    width = state.device_function.resolved_block_size(block_id)
    if (
        isinstance(width, int)
        and width > 1
        and (not isinstance(size, int) or (size > width and size % width != 0))
    ):
        from helion.language.memory_ops import _record_pad_info

        _record_pad_info(state, tensor, tensor_dim, block_id)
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
                eff_ndim = tensor.ndim + trailing_unit_dims(state, tensor)
                dim_from_end = eff_ndim - 1 - tensor_dim
                bitwidth = tensor.dtype.itemsize * 8
                required = backend._get_pallas_required_alignment(
                    dim_from_end, eff_ndim, bitwidth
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
