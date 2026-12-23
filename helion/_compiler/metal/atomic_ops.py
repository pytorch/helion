"""Metal lowering for relaxed float32 atomic accumulation."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import cast

import torch

from ... import exc
from ...language import _decorators
from ...language.atomic_ops import _to_ast_values
from ...language.atomic_ops import atomic_add
from ...language.atomic_ops import atomic_sem
from ..ast_extension import expr_from_string
from ..compile_environment import CompileEnvironment
from ..compile_environment import _to_sympy
from ..host_function import HostFunction
from ..indexing_strategy import SubscriptIndexing
from ..indexing_strategy import _block_size_origin
from ..indexing_strategy import _get_tile_with_offset_info
from ..indexing_strategy import _scalar_tensor_index_ast
from ..loop_dependency_checker import INTRA_LOOP_RAW_BARRIER_META
from ..tile_strategy import DeviceGridState
from ..tile_strategy import DeviceLoopState
from .msl_expr import ATOMIC_ADD
from .msl_expr import is_atomic_add
from .multi_root import _and_into_mask
from .multi_root import emitted_names
from .multi_root import store_reads
from .search_surface import metal_atomic_combine

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..device_function import DeviceFunction
    from ..inductor_lowering import CodegenState
    from ..tile_strategy import LoopDimInfo


@_decorators.codegen(atomic_add, "metal")
def _(state: CodegenState) -> ast.AST:
    target, index = state.proxy_arg(0), state.proxy_arg(1)
    sem = atomic_sem(state.proxy_args)
    assert isinstance(target, torch.Tensor) and isinstance(index, list)
    host = HostFunction.current()
    if target not in host.tensor_to_origin:
        raise exc.AtomicOnDeviceTensor("atomic_add")
    if target.dtype != torch.float32 or sem != "relaxed":
        raise exc.BackendUnsupported(
            "metal",
            f"hl.atomic_add on {target.dtype} with sem={sem!r}; "
            "only relaxed float32 add is supported",
        )
    node = state.fx_node
    if node is None or node.users:
        raise exc.BackendUnsupported("metal", "hl.atomic_add with a used old value")
    if len(host.device_ir.grid_block_ids) != 1 or len(host.device_ir.phases) > 1:
        raise exc.BackendUnsupported("metal", "hl.atomic_add outside a single root")
    if node.meta.get(INTRA_LOOP_RAW_BARRIER_META):
        raise exc.BackendUnsupported("metal", "hl.atomic_add requiring a RAW barrier")

    env = CompileEnvironment.current()
    fn = state.device_function
    strategy = fn.tile_strategy
    shape = SubscriptIndexing.compute_shape(target, index, state)
    operand = state.proxy_arg(2)
    if isinstance(operand, torch.Tensor) and (
        operand.ndim > len(shape)
        or any(
            not env.known_equal(a, 1) and not env.known_equal(a, b)
            for a, b in zip(reversed(operand.shape), reversed(shape), strict=False)
        )
    ):
        raise exc.BackendUnsupported(
            "metal", "hl.atomic_add with a non-broadcastable value"
        )
    for k in index:
        if not isinstance(k, slice):
            continue
        # normalize_slice checks only a literal step, and the subscript
        # writes a symbolic one into the source as the bare symbol.
        if isinstance(k.step, torch.SymInt):
            raise exc.BackendUnsupported(
                "metal", "hl.atomic_add over a slice with a symbolic step"
            )
        # normalize_slice clips a slice to its dim, but keeps two symbolic
        # bounds as written: a negative one, which PyTorch counts from the
        # end, is refused, and the elements past the dim are guarded off.
        if _symbolic_bounds(k) and not all(
            env.known_nonnegative(_to_sympy(bound)) for bound in (k.start, k.stop)
        ):
            raise exc.BackendUnsupported(
                "metal", "hl.atomic_add over a slice with a bound that may be negative"
            )
    blocks: set[int] = set()
    for size in shape:
        if env.known_equal(size, 1):
            continue
        block = env.resolve_block_id(size)
        if block is None:
            raise exc.BackendUnsupported(
                "metal",
                "hl.atomic_add with a non-singleton index dimension without a tile block",
            )
        if block in blocks:
            raise exc.BackendUnsupported(
                "metal", "hl.atomic_add over a repeated index block"
            )
        blocks.add(block)
    # Each element of an index block needs a writer of its own, which the
    # threads and lanes of the active loop over the block provide.  A block
    # with no active loop (a free hl.arange block, a registered block size
    # that no loop uses, a block whose loop has exited) would add once per
    # thread instead of once per element.
    if any(not state.codegen.active_device_loops.get(block) for block in blocks):
        raise exc.BackendUnsupported(
            "metal", "hl.atomic_add over an index block with no active loop"
        )
    # The logical shape, not the offset, counts writers. For example, a
    # stride-zero view wants one add per logical index, all to one address.
    axes = tuple(
        sorted(
            {
                axis
                for block in blocks
                if (strategy.thread_extent_for_block_id(block) or 1) > 1
                and (axis := strategy.thread_axis_for_block_id(block)) is not None
            }
        )
    )
    if any(
        (strategy.thread_extent_for_block_id(block) or 1) > 1
        and strategy.thread_axis_for_block_id(block) in axes
        for block in state.codegen.active_device_loops.keys() - blocks
    ):
        raise exc.BackendUnsupported(
            "metal", "hl.atomic_add over mixed thread ownership"
        )
    writer_lanes, replica_lanes = _lane_roles(state, blocks)

    value = _addend(state)
    state, bounded, wrapped = _wrap_negative_indices(state, target, index)
    indexing = SubscriptIndexing.create(state, target, index, for_store=True)
    for dim, (pos, name) in wrapped.items():
        # The subscript takes ``tile.index + offset`` from the tile, not from
        # the wrapped value: such an index must not be negative.
        expr = expr_from_string(indexing.dim_index_exprs[dim])
        if not any(
            isinstance(node, ast.Name) and node.id == name for node in ast.walk(expr)
        ) and not _tile_offset_nonnegative(state, index[pos], pos):
            raise exc.BackendUnsupported(
                "metal", "hl.atomic_add at a tile.index + offset that may be negative"
            )
    ptr = expr_from_string(
        f"{fn.tensor_arg(target).name} + {{offset}}",
        offset=indexing.broadcast_offset(state, shape),
    )
    # The lane jam copies dependent statements per lane. Keep logical
    # ownership explicit even if a stride-zero offset simplifies to a scalar.
    owners = "".join(f"{lane}," for lane in sorted(writer_lanes))
    call = expr_from_string(
        f"{ATOMIC_ADD}({{ptr}}, {{value}}, {{mask}}, {axes!r}, ({owners}))",
        ptr=ptr,
        value=value,
        mask=indexing.mask_expr,
    )
    assert isinstance(call, ast.Call)
    # Each SIMD group sums its lanes' adds to one address first.
    if metal_atomic_combine(fn.config) and combinable_target(target):
        call.keywords.append(ast.keyword(arg="combine", value=ast.Constant(True)))
    # Bound what the offset addresses: a wrapped index, the index of
    # ``tile.index + offset``, a tile whose loop may pass the dim, or a slice
    # whose two symbolic bounds normalize_slice kept as written.
    guards = [
        f"({expr}) >= 0 and ({expr}) < {fn.tensor_size(target, dim).name}"
        for dim in bounded
        for expr in (indexing.dim_index_exprs[dim],)
    ]
    guards += [f"{lane} == 0" for lane in sorted(replica_lanes)]
    if guards:
        _and_into_mask(call, " and ".join(guards))
    return call


def _known_layout(target: torch.Tensor) -> list[tuple[int, int]] | None:
    """``target``'s (size, stride) per dim when every call the kernel serves
    has them (``backend.static_extent``, ``CompileEnvironment.known_stride``),
    else None."""
    from .backend import static_extent

    env = CompileEnvironment.current()
    layout = []
    for dim, size in enumerate(target.shape):
        extent = static_extent(size)
        stride = env.known_stride(target, dim)
        if extent is None or stride is None:
            return None
        layout.append((extent, stride))
    return layout


def combinable_target(target: torch.Tensor) -> bool:
    """Whether ``metal_atomic_combine`` can combine adds to ``target``: its
    layout is known (:func:`_known_layout`) and its element offsets fit an
    ``int``, which the lanes compare (``msl_ast_walker._combined_atomic_add``)."""
    layout = _known_layout(target)
    return (
        layout is not None
        and sum((size - 1) * abs(stride) for size, stride in layout) < 2**31
    )


def lane_distinct(target: torch.Tensor, index: Sequence[object]) -> bool:
    """Whether an ``hl.atomic_add`` into a :func:`combinable_target` is
    known to give each lane of a loop its own address: every element of its
    index is a tile or a slice, and the target's layout rules out that two
    indices name one element (its dims of size above 1, by increasing
    stride, each step past the span of the ones before, as
    ``metal_jit._overlaps_itself`` checks; a layout that fails the check may
    still be free of overlap).  A value read or computed (a gather, a
    bucket), a scalar, or a view the check can't clear (expanded, sliding
    windows) may give many lanes one address."""
    if not all(
        isinstance(k, slice)
        or (isinstance(k, torch.SymInt) and _block_size_origin(k) is not None)
        for k in index
    ):
        return False
    layout = _known_layout(target)
    if layout is None:
        return False
    span = 1
    for stride, size in sorted((abs(st), sz) for sz, st in layout if sz > 1):
        if stride < span:
            return False
        span = stride * size
    return True


def _lane_roles(state: CodegenState, blocks: set[int]) -> tuple[set[str], set[str]]:
    """The lane loops around the atomic: those that walk its index blocks
    (writers, each lane adding its own elements) and those that walk only
    reduction blocks of a grid (replicas, whose lane 0 adds for all).

    Each lane is judged by its own blocks: a loop's ``lane_loop_blocks``
    may leave some out (``PerThreadFlattenedTileStrategy``'s device loop
    fills only ``lane_loop_block_ids``).
    """
    env = CompileEnvironment.current()
    writers: set[str] = set()
    replicas: set[str] = set()
    for loops in state.codegen.active_device_loops.values():
        for loop in loops:
            if not isinstance(loop, (DeviceGridState, DeviceLoopState)):
                continue
            covered: set[int] = set()
            for lane, _extent in loop.lane_loops:
                lane_blocks = loop.lane_loop_block_ids.get(lane, frozenset())
                covered.update(lane_blocks)
                if not lane_blocks:
                    raise exc.BackendUnsupported(
                        "metal", "hl.atomic_add with unknown lane ownership"
                    )
                if lane_blocks <= blocks:
                    writers.add(lane)
                elif lane_blocks & blocks:
                    raise exc.BackendUnsupported(
                        "metal", "hl.atomic_add over mixed lane ownership"
                    )
                elif isinstance(loop, DeviceGridState) and all(
                    env.block_sizes[block].reduction for block in lane_blocks
                ):
                    replicas.add(lane)
                else:
                    raise exc.BackendUnsupported(
                        "metal", "hl.atomic_add replicated by a non-reduction lane loop"
                    )
            if not loop.lane_loop_blocks <= covered:
                raise exc.BackendUnsupported(
                    "metal", "hl.atomic_add with unknown lane ownership"
                )
    return writers, replicas


def _addend(state: CodegenState) -> ast.AST:
    """The value to add. A rank-zero host tensor is read where the atomic
    runs, as a rank-zero index is (``MetalBackend.scalar_tensor_index_expr``)."""
    operand, value = state.proxy_arg(2), state.ast_args[2]
    if isinstance(operand, torch.Tensor) and operand.ndim == 0:
        assert isinstance(value, ast.AST)
        value = _scalar_tensor_index_ast(state, operand, value, direct_index=False)
    (value,) = _to_ast_values([value])
    return value


def _wrap_negative_indices(
    state: CodegenState, target: torch.Tensor, index: list[object]
) -> tuple[CodegenState, list[int], dict[int, tuple[int, str]]]:
    """Read each index known only at run time once and wrap its negative
    values, as PyTorch indexing does, for the subscript to address.

    Returns the new state; the target dims whose index can still leave the
    target: those indices, literals not known to lie inside their dim,
    tiles whose loop may pass it, and slices with two symbolic bounds,
    which ``normalize_slice`` keeps as written (it clips the others to the
    dim); and, by dim, the position and the wrapped name of each index
    wrapped.
    """
    fn = state.device_function
    exprs = state.ast_args[1]
    assert isinstance(exprs, (list, tuple))
    resolved = list(exprs)
    bounded: list[int] = []
    wrapped: dict[int, tuple[int, str]] = {}
    entries = [(pos, k) for pos, k in enumerate(index) if k is not None]
    for dim, (pos, k) in enumerate(entries):
        size = target.size(dim)
        if isinstance(k, int):
            # The subscript wraps a negative literal itself.
            if not (isinstance(size, int) and -size <= k < size):
                bounded.append(dim)
            continue
        if isinstance(k, torch.SymInt) and (tile := _block_size_origin(k)) is not None:
            if not _tile_inside(state, tile.block_id, size):
                bounded.append(dim)
            continue
        if isinstance(k, slice):
            if _symbolic_bounds(k):
                bounded.append(dim)
            continue
        if not isinstance(k, (torch.Tensor, torch.SymInt)):
            continue
        expr = exprs[pos]
        if isinstance(k, torch.Tensor) and k.ndim == 0:
            assert isinstance(expr, ast.AST)
            expr = _scalar_tensor_index_ast(state, k, expr)
        elif not isinstance(expr, ast.AST):
            expr = expr_from_string(fn.literal_expr(k))
        raw = state.codegen.lift(expr, dce=True, prefix="index").id
        extent = fn.tensor_size(target, dim).name
        name = state.codegen.lift(
            expr_from_string(f"{raw} + {extent} if {raw} < 0 else {raw}"),
            dce=True,
            prefix="index",
        )
        resolved[pos] = name
        wrapped[dim] = (pos, name.id)
        bounded.append(dim)
    state = state._replace(ast_args=[state.ast_args[0], resolved, *state.ast_args[2:]])
    return state, bounded, wrapped


def _symbolic_bounds(index: slice) -> bool:
    """Whether both bounds of ``index`` are symbolic, as ``normalize_slice``
    leaves a slice it keeps as written (and one whose literal stop it
    raised to a clipped symbolic start)."""
    return isinstance(index.start, torch.SymInt) and isinstance(
        index.stop, torch.SymInt
    )


def _loop_info(state: CodegenState, block: int) -> LoopDimInfo | None:
    """The range of the innermost active loop over ``block``, if any."""
    graph = None if state.fx_node is None else state.fx_node.graph
    block = CompileEnvironment.current().resolve_codegen_block_id(
        block, state.codegen, graph
    )
    loops = state.codegen.active_device_loops.get(block)
    return loops[-1].block_id_to_info.get(block) if loops else None


def _begins_nonnegative(info: LoopDimInfo | None) -> bool:
    return (
        info is not None
        and info.begin_expr is not None
        and CompileEnvironment.current().known_nonnegative(info.begin_expr)
    )


def _tile_inside(state: CodegenState, block: int, size: int | torch.SymInt) -> bool:
    """Whether the tile of ``block`` indexes only inside a dim of ``size``:
    its loop begins at zero or above and ends at the dim's end."""
    info = _loop_info(state, block)
    return (
        info is not None
        and _begins_nonnegative(info)
        and info.is_end_matching_keyed(size)
    )


def _tile_offset_nonnegative(state: CodegenState, index: object, pos: int) -> bool:
    """Whether the subscript at ``pos`` is ``tile.index + offset`` with an
    offset and a loop begin known to be zero or above."""
    tile = _get_tile_with_offset_info(index, state.fx_node, pos)
    return (
        tile is not None
        and CompileEnvironment.current().known_nonnegative(_to_sympy(tile.offset))
        and _begins_nonnegative(_loop_info(state, tile.block_id))
    )


def guard_atomic_adds(fn: DeviceFunction, dims: tuple[int, int, int]) -> None:
    """Elect a writer on launch axes not part of the atomic's logical index."""
    body = cast("list[ast.stmt]", fn.body)
    if not any(is_atomic_add(node) for stmt in body for node in ast.walk(stmt)):
        return
    context = cast("list[ast.stmt]", [*fn.preamble, *body])
    for atomic in store_reads(
        body, context, emitted_names(fn, context), prove_values=True, find=is_atomic_add
    ):
        axes = atomic.node.args[3]
        replicas = {i for i, size in enumerate(dims) if size > 1} - set(
            ast.literal_eval(axes)
        )
        if atomic.matmul or replicas & (
            atomic.address_axes
            | atomic.value_axes
            | atomic.mask_axes
            | atomic.control_axes
        ):
            raise exc.BackendUnsupported(
                "metal", "hl.atomic_add has no provable writer"
            )
        if replicas:
            _and_into_mask(
                atomic.node, " and ".join(f"tid[{a}] == 0" for a in sorted(replicas))
            )
