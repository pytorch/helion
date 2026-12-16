"""Static FX slicing, memory-slot preservation and dependency checks for Triton."""

from __future__ import annotations

import ast
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import cast

import torch

from ..._utils import next_power_of_2
from ...language import _tracing_ops
from ...language import creation_ops
from ...language import matmul_ops
from ...language import memory_ops
from ..active_blocks import active_block_ids
from ..active_blocks import unused_block_ids
from ..ast_extension import ExtendedAST
from ..ast_extension import LoopType
from ..compile_environment import CompileEnvironment
from ..compile_environment import ReductionLoopBlockSizeSource
from ..device_function import MEMORY_OP_SLOT_OVERRIDE_META
from ..device_function import MemoryOpSlotOverride
from ..fx_side_effects import is_impure_node
from ..indexing_strategy import SLICE_RDIM_BLOCK_IDS_META
from ..indexing_strategy import is_block_size_index
from ..utils import compute_slice_size

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from torch.fx.node import Argument

    from ..compile_environment import BlockSizeInfo
    from ..device_function import DeviceFunction
    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..host_function import HostFunction

# Pure elementwise / cast ops that preserve shape (or broadcast scalars/size-1
# operands) and are safe to clone per axis slice.
ELEMENTWISE_SLICE_TARGETS: frozenset[object] = frozenset(
    {
        torch.ops.prims.convert_element_type.default,
        torch.ops.aten.to.dtype,
        torch.ops.aten.to.dtype_layout,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.mul.Scalar,
        torch.ops.aten.add.Tensor,
        torch.ops.aten.add.Scalar,
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.sub.Scalar,
        torch.ops.aten.div.Tensor,
        torch.ops.aten.div.Scalar,
        torch.ops.aten.neg.default,
        torch.ops.aten.abs.default,
        torch.ops.aten.relu.default,
        torch.ops.aten.silu.default,
        torch.ops.aten.gelu.default,
        torch.ops.aten.sigmoid.default,
        torch.ops.aten.tanh.default,
        torch.ops.aten.exp.default,
        torch.ops.aten.exp2.default,
        torch.ops.aten.clamp.default,
        torch.ops.aten.maximum.default,
        torch.ops.aten.minimum.default,
        torch.ops.aten.where.self,
        operator.mul,
        operator.add,
        operator.sub,
        operator.truediv,
        operator.neg,
        _tracing_ops._mask_to,
    }
)

_FRESH_ALLOC_FUNCS: frozenset[str] = frozenset(
    {
        "empty",
        "zeros",
        "ones",
        "full",
        "empty_like",
        "zeros_like",
        "ones_like",
        "full_like",
    }
)


# ---------------------------------------------------------------------------
# Dimension, Metadata, and Slot-Pinning Primitives
# ---------------------------------------------------------------------------


def concrete_int(env: CompileEnvironment, dim: object) -> int | None:
    """Return concrete static ``int`` value of ``dim`` without adding guards or
    specializing dynamic ``SymInt`` inputs.
    """
    if isinstance(dim, int):
        return dim
    if isinstance(dim, torch.SymInt):
        bid = env.get_block_id(dim)
        if bid is not None:
            bs = env.block_sizes[bid]
            if not bs.reduction:
                return None
            return concrete_int(env, bs.size)
        expr = dim._sympy_()
        if expr.is_Integer:
            return int(cast("Any", expr))
    return None


def dim_hint_and_block_id(
    env: CompileEnvironment, dim: object
) -> tuple[int | None, int | None]:
    """Return ``(size_hint, tunable_block_id)`` for a tensor dimension."""
    if isinstance(dim, int):
        return dim, None
    if isinstance(dim, torch.SymInt):
        bid = env.get_block_id(dim)
        if bid is not None:
            bs = env.block_sizes[bid]
            if not bs.reduction:
                spec = env.config_spec.block_sizes
                try:
                    bs_spec = spec.block_id_lookup(bid)
                    return int(bs_spec.size_hint), bid
                except KeyError:
                    return concrete_int(env, bs.size), bid
            return concrete_int(env, bs.size), None
        val = concrete_int(env, dim)
        if val is not None:
            return val, None
        return env.size_hint(dim), None
    return None, None


def node_tensor_val(node: object) -> torch.Tensor | None:
    """Return ``node.meta["val"]`` if ``node`` is an FX node with a Tensor value."""
    if isinstance(node, torch.fx.Node):
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor):
            return val
    return None


def copy_node_meta(src: torch.fx.Node, val: object) -> dict[str, Any]:
    """Copy provenance metadata from ``src`` with replacement ``meta["val"]``."""
    meta: dict[str, Any] = {}
    for key in ("location", "stack_trace", "source_fn_stack", "nn_module_stack"):
        if key in src.meta:
            meta[key] = src.meta[key]
    meta["val"] = val
    return meta


def replace_shape_dim(
    env: CompileEnvironment,
    tensor: torch.Tensor,
    axis: int,
    new_dim: int | torch.SymInt,
) -> torch.Tensor:
    """Allocate a FakeTensor matching ``tensor`` with ``shape[axis] = new_dim``."""
    shape: list[int | torch.SymInt] = list(tensor.shape)
    shape[axis] = new_dim
    with env.fake_mode:
        return tensor.new_empty(shape)


def call_fx_function(
    graph: torch.fx.Graph,
    target: object,
    args: tuple[object, ...],
    kwargs: dict[str, Argument] | None = None,
) -> torch.fx.Node:
    """Type-checked wrapper around ``graph.call_function``."""
    assert callable(target)
    return graph.call_function(
        cast("Callable[..., Any]", target),
        cast("tuple[Argument, ...]", args),
        kwargs,
    )


def allocate_private_subtile_rdim(env: CompileEnvironment, width: int) -> BlockSizeInfo:
    """Allocate a dedicated non-rollable reduction dim of static ``width``.

    Unlike ``env.allocate_reduction_dimension``, this never reuses an existing
    reduction dim that may belong to ``config_spec.reduction_loops`` and be
    rolled to a smaller block size under a candidate config.
    """
    rdim_idx = env.allocate_block_size(
        width,
        reduction=True,
        source=ReductionLoopBlockSizeSource(),
        hint=next_power_of_2(width),
    )
    rdim = env.block_sizes[rdim_idx]
    rdim.literal_size = True
    return rdim


def compute_inactive_reduction_block_ids(
    fn: DeviceFunction,
    reserved_rdim_ids: Collection[int],
    private_rdim_ids: Collection[int],
) -> frozenset[int]:
    """Return pre-allocated or retired reduction block IDs unused by ``fn``."""
    if not reserved_rdim_ids:
        return frozenset()
    env = CompileEnvironment.current()
    graphs = fn.codegen.codegen_graphs
    used = active_block_ids(graphs, (), env) | frozenset(
        bid
        for graph_info in graphs
        for node in graph_info.graph.nodes
        for bid in node.meta.get(SLICE_RDIM_BLOCK_IDS_META, {}).values()
    )
    private_set = set(private_rdim_ids)
    inactive = private_set - used
    orig_reserved = set(reserved_rdim_ids) - private_set
    if orig_reserved:
        inactive |= unused_block_ids(graphs, orig_reserved, used_block_ids=used)
    return frozenset(inactive)


def snapshot_memory_op_slots(
    device_ir: DeviceIR,
) -> dict[torch.fx.Node, tuple[MemoryOpSlotOverride, ...]]:
    """Capture pre-rewrite config slot indices for every reachable load/store."""
    from ..device_ir import codegen_node_order
    from ..device_ir import takes_indexing_slot
    from ..device_ir_analysis import _load_needs_eviction_tunable

    slots: dict[torch.fx.Node, list[MemoryOpSlotOverride]] = {}
    mem_idx = 0
    evict_idx = 0
    load_cm_idx = 0
    store_cm_idx = 0
    epilogue_group_mem_idx: dict[object, int] = {}

    for _graph_id, node in codegen_node_order(
        device_ir.graphs, device_ir.root_ids, unreached=False
    ):
        if node.op != "call_function":
            continue
        if node.target is memory_ops.load:
            evict: int | None = None
            if _load_needs_eviction_tunable(node):
                evict = evict_idx
                evict_idx += 1
            lcm = load_cm_idx
            load_cm_idx += 1
            midx: int | None = None
            if takes_indexing_slot(node):
                midx = mem_idx
                mem_idx += 1
            slots.setdefault(node, []).append(
                MemoryOpSlotOverride(
                    indexing_index=midx,
                    eviction_index=evict,
                    cache_modifier_index=lcm,
                )
            )
        elif node.target is memory_ops.store:
            # Every store (including StackTensor stores) consumes an indexing
            # slot, matching ``takes_indexing_slot`` and ``memory_ops.store``.
            egid = node.meta.get("epilogue_subtile_group_id")
            if egid is None:
                midx = mem_idx
                mem_idx += 1
            elif node.meta.get("epilogue_subtile_primary_output", False):
                midx = mem_idx
                mem_idx += 1
                epilogue_group_mem_idx[egid] = midx
            else:
                midx = epilogue_group_mem_idx.get(egid)
            scm = store_cm_idx
            store_cm_idx += 1
            slots.setdefault(node, []).append(
                MemoryOpSlotOverride(
                    indexing_index=midx,
                    eviction_index=None,
                    cache_modifier_index=scm,
                )
            )
    return {node: tuple(overrides) for node, overrides in slots.items()}


def reachable_graph_infos(device_ir: DeviceIR) -> list[GraphInfo]:
    """Return ``GraphInfo`` objects reachable from ``device_ir.root_ids`` in order,
    excluding unreachable ``ReductionLoopGraphInfo`` / rolled bookkeeping copies.
    """
    from ..device_ir import control_flow_child_graph_ids

    by_id = {g.graph_id: g for g in device_ir.graphs}
    seen: set[int] = set()
    ordered: list[GraphInfo] = []

    def _visit(gid: int) -> None:
        if gid in seen or gid not in by_id:
            return
        seen.add(gid)
        info = by_id[gid]
        ordered.append(info)
        for node in info.graph.nodes:
            for child_id in control_flow_child_graph_ids(node):
                _visit(child_id)

    for root_id in device_ir.root_ids:
        _visit(root_id)
    return ordered


def attach_untouched_memory_op_slots(
    device_ir: DeviceIR,
    slots: Mapping[torch.fx.Node, tuple[MemoryOpSlotOverride, ...]],
) -> None:
    """Pin pre-rewrite slots onto all surviving untouched loads and stores."""
    for ginfo in reachable_graph_infos(device_ir):
        for node in ginfo.graph.nodes:
            if node in slots and MEMORY_OP_SLOT_OVERRIDE_META not in node.meta:
                node.meta[MEMORY_OP_SLOT_OVERRIDE_META] = slots[node]


def finalize_rewritten_graphs(
    device_ir: DeviceIR, modified_graphs: Sequence[GraphInfo]
) -> None:
    """Prepare lowerings and refresh tile/mask metadata on rewritten graphs."""
    from contextlib import nullcontext

    from torch._inductor.virtualized import V

    from ..device_ir import add_tile_with_offset_metadata
    from ..device_ir import remove_unnecessary_tile_index
    from ..inductor_lowering import GraphLowering
    from ..inductor_lowering import _LazyGraphModule
    from ..inductor_lowering import compile_lock
    from ..inductor_lowering import prepare_node_lowering
    from ..node_masking import remove_unnecessary_masking

    if not modified_graphs:
        return
    device_ir._rebind_control_flow_captures()
    env = CompileEnvironment.current()
    ir_ctx = (
        device_ir.host_function.lent_device_ir(device_ir)
        if device_ir.host_function is not None
        else nullcontext()
    )
    with ir_ctx:
        for ginfo in modified_graphs:
            graph = ginfo.graph
            unlowered = [
                n
                for n in graph.nodes
                if n.op == "call_function" and "lowering" not in n.meta
            ]
            if unlowered:
                with compile_lock:
                    graph_lowering = GraphLowering(
                        _LazyGraphModule({}, graph),
                        shape_env=env.shape_env,
                    )
                    with V.set_graph_handler(graph_lowering):
                        for node in unlowered:
                            loc = node.meta.get("location")
                            if loc is not None:
                                with loc:
                                    prepare_node_lowering(graph_lowering, node)
                            else:
                                prepare_node_lowering(graph_lowering, node)
            add_tile_with_offset_metadata(ginfo)
            remove_unnecessary_tile_index(graph)
            remove_unnecessary_masking(graph)


# ---------------------------------------------------------------------------
# Generic FX Axis Slicing & Cloning Engine
# ---------------------------------------------------------------------------


def is_transpose_2d(node: torch.fx.Node) -> bool:
    """Return True if ``node`` is a 2D transpose (``permute([1, 0])`` or ``transpose``)."""
    if node.op != "call_function":
        return False
    if node.target is torch.ops.aten.permute.default:
        return len(node.args) == 2 and list(cast("Sequence[int]", node.args[1])) == [
            1,
            0,
        ]
    if node.target is torch.ops.aten.transpose.int:
        if len(node.args) != 3:
            return False
        d0, d1 = node.args[1], node.args[2]
        return (
            isinstance(d0, int)
            and isinstance(d1, int)
            and {d0 % 2, d1 % 2}
            == {
                0,
                1,
            }
        )
    return False


def is_broadcast_invariant_along(
    env: CompileEnvironment, arg: object, axis: int
) -> bool:
    """Return True if ``arg`` does not vary along ``axis`` of a 2D tensor."""
    if not isinstance(arg, torch.fx.Node):
        return True
    val = arg.meta.get("val")
    if not isinstance(val, torch.Tensor):
        return True
    if val.ndim == 0:
        return True
    if val.ndim == 1:
        if axis == 0:
            return True
        return concrete_int(env, val.size(0)) == 1
    if val.ndim == 2:
        return concrete_int(env, val.size(axis)) == 1
    return False


def map_logical_axis_to_subscript_slice(
    env: CompileEnvironment,
    tensor: torch.Tensor,
    index: Sequence[object],
    logical_axis: int,
    full_d: int,
) -> tuple[int, int] | None:
    """Map output dim ``logical_axis`` to ``(index_pos, start_base)`` if it is a
    contiguous unit-step static slice of length ``full_d``.
    """
    in_dim = 0
    out_dim = 0
    for pos, idx in enumerate(index):
        if idx is None:
            if out_dim == logical_axis:
                return None
            out_dim += 1
        elif isinstance(idx, int):
            in_dim += 1
        elif isinstance(idx, slice):
            if in_dim >= tensor.ndim:
                return None
            dim_size = tensor.size(in_dim)
            in_dim += 1
            if out_dim == logical_axis:
                if idx.step not in (None, 1):
                    return None
                start_base = 0 if idx.start is None else idx.start
                if not isinstance(start_base, int) or start_base < 0:
                    return None
                if idx.stop is None:
                    stop_bound = concrete_int(env, dim_size)
                elif isinstance(idx.stop, int):
                    stop_bound = idx.stop
                else:
                    return None
                if (
                    stop_bound is None
                    or stop_bound < 0
                    or stop_bound - start_base != full_d
                ):
                    return None
                span = concrete_int(env, compute_slice_size(idx, dim_size))
                if span != full_d:
                    return None
                return pos, start_base
            out_dim += 1
        elif isinstance(idx, torch.fx.Node):
            ival = idx.meta.get("val")
            if isinstance(ival, torch.SymInt):
                in_dim += 1
                if is_block_size_index(ival):
                    if out_dim == logical_axis:
                        return None
                    out_dim += 1
            elif isinstance(ival, int):
                in_dim += 1
            elif isinstance(ival, torch.Tensor):
                in_dim += 1
                if out_dim <= logical_axis < out_dim + ival.ndim:
                    return None
                out_dim += ival.ndim
            else:
                return None
        else:
            return None
    return None


def can_slice_node(
    env: CompileEnvironment,
    node: torch.fx.Node,
    axis: int,
    full_d: int,
    already_sliced: Collection[torch.fx.Node],
    memo: dict[tuple[torch.fx.Node, int], bool] | None = None,
    *,
    sliced_axis: int | None = None,
) -> bool:
    """Return True if ``node``'s 2D cone can be sliced along ``axis``.

    Nodes in ``already_sliced`` are assumed to be sliced along ``sliced_axis``
    (which defaults to the initial ``axis`` of the top-level call and is
    preserved across 2D transposes so ``s.T`` on a square ``[D, D]`` ``s``
    does not falsely match).
    """
    if sliced_axis is None:
        sliced_axis = axis
    if memo is None:
        memo = {}
    key = (node, axis)
    if key in memo:
        return memo[key]
    memo[key] = False  # cycle guard

    if node in already_sliced:
        ok = axis == sliced_axis
        memo[key] = ok
        return ok

    val = node_tensor_val(node)
    if val is None or val.ndim != 2:
        return False
    if concrete_int(env, val.size(axis)) != full_d:
        return False

    if node.op != "call_function":
        return False

    target = node.target
    if target is memory_ops.load:
        tensor_node = node.args[0]
        index = node.args[1]
        extra_mask = node.args[2] if len(node.args) > 2 else None
        if extra_mask is not None and not is_broadcast_invariant_along(
            env, extra_mask, axis
        ):
            return False
        tval = node_tensor_val(tensor_node)
        if tval is None or not isinstance(index, (list, tuple)):
            return False
        ok = (
            map_logical_axis_to_subscript_slice(env, tval, index, axis, full_d)
            is not None
        )
        memo[key] = ok
        return ok

    if is_transpose_2d(node):
        src = node.args[0]
        ok = isinstance(src, torch.fx.Node) and can_slice_node(
            env, src, 1 - axis, full_d, already_sliced, memo, sliced_axis=sliced_axis
        )
        memo[key] = ok
        return ok

    if target is creation_ops.full:
        shape_arg = node.args[0]
        if not isinstance(shape_arg, (list, tuple)) or len(shape_arg) != 2:
            return False
        fill_val = node.args[1]
        if (
            isinstance(fill_val, torch.fx.Node)
            and node_tensor_val(fill_val) is not None
        ):
            return False
        memo[key] = True
        return True

    if target is _tracing_ops._new_var:
        src = node.args[0]
        ok = isinstance(src, torch.fx.Node) and can_slice_node(
            env, src, axis, full_d, already_sliced, memo, sliced_axis=sliced_axis
        )
        memo[key] = ok
        return ok

    if target in ELEMENTWISE_SLICE_TARGETS:
        if any(
            isinstance(v, torch.fx.Node)
            and (v in already_sliced or not is_broadcast_invariant_along(env, v, axis))
            for v in node.kwargs.values()
        ):
            return False
        for arg in node.args:
            if isinstance(arg, torch.fx.Node) and arg in already_sliced:
                if axis != sliced_axis:
                    return False
                continue
            if is_broadcast_invariant_along(env, arg, axis):
                continue
            if not isinstance(arg, torch.fx.Node) or not can_slice_node(
                env, arg, axis, full_d, already_sliced, memo, sliced_axis=sliced_axis
            ):
                return False
        memo[key] = True
        return True

    return False


def can_slice_elementwise_step(
    env: CompileEnvironment,
    node: torch.fx.Node,
    axis: int,
    full_d: int,
    already_sliced: Collection[torch.fx.Node],
    *,
    sliced_axis: int | None = None,
) -> bool:
    """Return True if ``node`` is a 2D elementwise user sliceable along ``axis``
    given ``already_sliced`` upstream nodes (sliced along ``sliced_axis``).
    """
    if sliced_axis is None:
        sliced_axis = axis
    if node.op != "call_function" or node.target not in ELEMENTWISE_SLICE_TARGETS:
        return False
    uval = node_tensor_val(node)
    if uval is None or uval.ndim != 2 or concrete_int(env, uval.size(axis)) != full_d:
        return False
    if any(
        isinstance(v, torch.fx.Node)
        and (v in already_sliced or not is_broadcast_invariant_along(env, v, axis))
        for v in node.kwargs.values()
    ):
        return False
    for arg in node.args:
        if arg in already_sliced:
            if axis != sliced_axis:
                return False
            continue
        if is_broadcast_invariant_along(env, arg, axis):
            continue
        if not isinstance(arg, torch.fx.Node) or not can_slice_node(
            env, arg, axis, full_d, already_sliced, sliced_axis=sliced_axis
        ):
            return False
    return True


def clone_sliced_node(
    env: CompileEnvironment,
    graph: torch.fx.Graph,
    node: torch.fx.Node,
    axis: int,
    full_d: int,
    start: int,
    stop: int,
    rdim: BlockSizeInfo,
    sliced_map: Mapping[torch.fx.Node, torch.fx.Node],
    cache: dict[tuple[torch.fx.Node, int], torch.fx.Node],
    slot_overrides: Mapping[torch.fx.Node, tuple[MemoryOpSlotOverride, ...]]
    | None = None,
    *,
    sliced_axis: int | None = None,
) -> torch.fx.Node:
    """Clone ``node``'s cone for ``[start:stop]`` along ``axis``."""
    if sliced_axis is None:
        sliced_axis = axis
    key = (node, axis)
    if key in cache:
        return cache[key]
    if node in sliced_map:
        assert axis == sliced_axis, (
            f"Pre-sliced node {node} was sliced along axis {sliced_axis}, "
            f"cannot substitute along axis {axis}"
        )
        cache[key] = sliced_map[node]
        return sliced_map[node]

    val = node_tensor_val(node)
    assert val is not None and val.ndim == 2
    target = node.target

    if target is memory_ops.load:
        tensor_node = node.args[0]
        index = list(cast("Sequence[object]", node.args[1]))
        tval = node_tensor_val(tensor_node)
        assert tval is not None
        mapped = map_logical_axis_to_subscript_slice(env, tval, index, axis, full_d)
        assert mapped is not None
        pos, start_base = mapped
        index[pos] = slice(start_base + start, start_base + stop, None)
        new_args = (tensor_node, index, *node.args[2:])
        new_node = call_fx_function(graph, target, new_args, dict(node.kwargs))
        new_node.meta = copy_node_meta(
            node, replace_shape_dim(env, val, axis, rdim.var)
        )
        new_node.meta[SLICE_RDIM_BLOCK_IDS_META] = {
            **node.meta.get(SLICE_RDIM_BLOCK_IDS_META, {}),
            pos: rdim.block_id,
        }
        if slot_overrides is not None and node in slot_overrides:
            new_node.meta[MEMORY_OP_SLOT_OVERRIDE_META] = slot_overrides[node]
        cache[key] = new_node
        return new_node

    if is_transpose_2d(node):
        src = cast("torch.fx.Node", node.args[0])
        sliced_src = clone_sliced_node(
            env,
            graph,
            src,
            1 - axis,
            full_d,
            start,
            stop,
            rdim,
            sliced_map,
            cache,
            slot_overrides,
            sliced_axis=sliced_axis,
        )
        new_args = (sliced_src, *node.args[1:])
        new_node = call_fx_function(graph, target, new_args, dict(node.kwargs))
        new_node.meta = copy_node_meta(
            node, replace_shape_dim(env, val, axis, rdim.var)
        )
        cache[key] = new_node
        return new_node

    if target is creation_ops.full:
        shape_arg = list(cast("Sequence[object]", node.args[0]))
        shape_arg[axis] = stop - start
        new_args = (shape_arg, *node.args[1:])
        new_node = call_fx_function(graph, target, new_args, dict(node.kwargs))
        new_node.meta = copy_node_meta(
            node, replace_shape_dim(env, val, axis, rdim.var)
        )
        cache[key] = new_node
        return new_node

    if target is _tracing_ops._new_var:
        src = cast("torch.fx.Node", node.args[0])
        sliced_src = clone_sliced_node(
            env,
            graph,
            src,
            axis,
            full_d,
            start,
            stop,
            rdim,
            sliced_map,
            cache,
            slot_overrides,
            sliced_axis=sliced_axis,
        )
        new_node = call_fx_function(graph, target, (sliced_src,), dict(node.kwargs))
        new_node.meta = copy_node_meta(
            node, replace_shape_dim(env, val, axis, rdim.var)
        )
        cache[key] = new_node
        return new_node

    assert target in ELEMENTWISE_SLICE_TARGETS, (
        f"Unexpected target in slice clone: {target}"
    )
    new_args_list: list[object] = []
    for arg in node.args:
        if isinstance(arg, torch.fx.Node) and arg in sliced_map:
            assert axis == sliced_axis, (
                f"Pre-sliced node {arg} was sliced along axis {sliced_axis}, "
                f"cannot substitute along axis {axis}"
            )
            new_args_list.append(sliced_map[arg])
        elif is_broadcast_invariant_along(env, arg, axis):
            new_args_list.append(arg)
        else:
            assert isinstance(arg, torch.fx.Node)
            new_args_list.append(
                clone_sliced_node(
                    env,
                    graph,
                    arg,
                    axis,
                    full_d,
                    start,
                    stop,
                    rdim,
                    sliced_map,
                    cache,
                    slot_overrides,
                    sliced_axis=sliced_axis,
                )
            )
    new_node = call_fx_function(graph, target, tuple(new_args_list), dict(node.kwargs))
    new_node.meta = copy_node_meta(node, replace_shape_dim(env, val, axis, rdim.var))
    cache[key] = new_node
    return new_node


def can_slice_store(
    env: CompileEnvironment,
    store_node: torch.fx.Node,
    axis: int,
    full_d: int,
) -> tuple[int, int] | None:
    """Return ``(subscript_pos, start_base)`` if ``store_node`` can be sliced along ``axis``."""
    if store_node.op != "call_function" or store_node.target is not memory_ops.store:
        return None
    if len(store_node.args) < 3:
        return None
    extra_mask = store_node.args[3] if len(store_node.args) > 3 else None
    if extra_mask is not None:
        return None
    tval = node_tensor_val(store_node.args[0])
    index = store_node.args[1]
    val = node_tensor_val(store_node.args[2])
    if (
        tval is None
        or val is None
        or val.ndim != 2
        or not isinstance(index, (list, tuple))
    ):
        return None
    if concrete_int(env, val.size(axis)) != full_d:
        return None
    return map_logical_axis_to_subscript_slice(env, tval, index, axis, full_d)


def emit_sliced_store(
    graph: torch.fx.Graph,
    store_node: torch.fx.Node,
    pos: int,
    start_base: int,
    start: int,
    stop: int,
    sliced_val: torch.fx.Node,
    rdim: BlockSizeInfo,
    *,
    tensor_override: torch.fx.Node | None = None,
    slot_overrides: Mapping[torch.fx.Node, tuple[MemoryOpSlotOverride, ...]]
    | None = None,
) -> torch.fx.Node:
    """Emit a ``[start:stop]`` slice of ``store_node`` preserving its config slots."""
    index = list(cast("Sequence[object]", store_node.args[1]))
    index[pos] = slice(start_base + start, start_base + stop, None)
    tensor_node = tensor_override if tensor_override is not None else store_node.args[0]
    new_node = call_fx_function(
        graph,
        memory_ops.store,
        (tensor_node, index, sliced_val, None),
    )
    new_node.meta = copy_node_meta(store_node, None)
    new_node.meta[SLICE_RDIM_BLOCK_IDS_META] = {
        **store_node.meta.get(SLICE_RDIM_BLOCK_IDS_META, {}),
        pos: rdim.block_id,
    }
    if slot_overrides is not None and store_node in slot_overrides:
        new_node.meta[MEMORY_OP_SLOT_OVERRIDE_META] = slot_overrides[store_node]
    return new_node


def consumer_dot_supports_subtile_accum(consumer_dot: torch.fx.Node) -> bool:
    """Return True if ``consumer_dot`` can accumulate subtiles in fp32 without
    extra low-precision rounding or invalid Triton accumulator dtypes.
    """
    cons_val = node_tensor_val(consumer_dot)
    if cons_val is None or cons_val.dtype not in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ):
        return False
    cons_acc = consumer_dot.args[2] if len(consumer_dot.args) > 2 else None
    if cons_acc is not None:
        acc_val = node_tensor_val(cons_acc)
        if acc_val is None or acc_val.dtype != torch.float32:
            return False
    return True


def emit_dot(
    graph: torch.fx.Graph,
    template: torch.fx.Node,
    lhs: torch.fx.Node,
    rhs: torch.fx.Node,
    acc: torch.fx.Node | None,
    out_dtype: object,
    val: torch.Tensor,
) -> torch.fx.Node:
    """Emit a ``matmul_ops.dot`` node preserving ``template`` provenance."""
    eff_out_dtype = None if acc is not None else out_dtype
    node = call_fx_function(
        graph, matmul_ops.dot, (lhs, rhs, acc, eff_out_dtype), dict(template.kwargs)
    )
    node.meta = copy_node_meta(template, val)
    return node


def emit_subtiled_consumer_dot(
    env: CompileEnvironment,
    graph: torch.fx.Graph,
    consumer_dot: torch.fx.Node,
    split_axis: int,
    subtile_operands: Iterable[tuple[torch.fx.Node, torch.fx.Node]],
) -> torch.fx.Node:
    """Emit a chain of subtiled ``matmul_ops.dot`` calls accumulating in fp32
    with a single final cast when ``consumer_dot`` has low-precision ``out_dtype``.

    Each entry in ``subtile_operands`` is ``(other_j, intermediate_j)``.
    """
    cons_acc = (
        cast("torch.fx.Node | None", consumer_dot.args[2])
        if len(consumer_dot.args) > 2
        else None
    )
    cons_val = node_tensor_val(consumer_dot)
    assert cons_val is not None
    need_cons_cast = cons_acc is None and cons_val.dtype != torch.float32
    if need_cons_cast:
        with env.fake_mode:
            cons_acc_val = torch.empty_like(cons_val, dtype=torch.float32)
        cons_eff_out_dtype: object = torch.float32
    else:
        cons_acc_val = cons_val
        cons_eff_out_dtype = (
            consumer_dot.args[3] if len(consumer_dot.args) > 3 else None
        )

    acc = cons_acc
    for other_j, intermediate_j in subtile_operands:
        lhs_j, rhs_j = (
            (other_j, intermediate_j) if split_axis == 0 else (intermediate_j, other_j)
        )
        acc = emit_dot(
            graph,
            consumer_dot,
            lhs_j,
            rhs_j,
            acc,
            cons_eff_out_dtype,
            cons_acc_val,
        )
    assert acc is not None
    if need_cons_cast:
        cast_node = call_fx_function(
            graph,
            torch.ops.prims.convert_element_type.default,
            (acc, cons_val.dtype),
        )
        cast_node.meta = copy_node_meta(consumer_dot, cons_val)
        acc = cast_node
    return acc


# ---------------------------------------------------------------------------
# Safety and dominance checks


def has_intervening_impure_ops(
    graph: torch.fx.Graph,
    start_node: torch.fx.Node,
    end_node: torch.fx.Node,
    allowed: Collection[torch.fx.Node],
) -> bool:
    """Return True if ``end_node`` does not follow ``start_node`` or if any
    impure node outside ``allowed`` appears strictly between them.
    """
    in_range = False
    for node in graph.nodes:
        if node is start_node:
            in_range = True
            continue
        if node is end_node:
            return not in_range
        if (
            in_range
            and node not in allowed
            and node.op not in ("placeholder", "output")
            and is_impure_node(node)
        ):
            return True
    return True


def collect_cloned_loads(
    env: CompileEnvironment,
    root: torch.fx.Node,
    axis: int,
    stop_nodes: Collection[torch.fx.Node],
    *,
    sliced_axis: int | None = None,
) -> list[torch.fx.Node]:
    """Collect all ``memory_ops.load`` nodes that :func:`clone_sliced_node` will
    clone when slicing ``root`` along ``axis`` with ``stop_nodes`` replaced.
    """
    if sliced_axis is None:
        sliced_axis = axis
    loads: list[torch.fx.Node] = []
    seen: set[tuple[torch.fx.Node, int]] = set()
    stack: list[tuple[torch.fx.Node, int]] = [(root, axis)]
    while stack:
        cur, cur_axis = stack.pop()
        key = (cur, cur_axis)
        if key in seen or (cur in stop_nodes and cur_axis == sliced_axis):
            continue
        seen.add(key)
        if cur.op != "call_function":
            continue
        if cur.target is memory_ops.load:
            loads.append(cur)
        elif is_transpose_2d(cur):
            src = cur.args[0]
            if isinstance(src, torch.fx.Node):
                stack.append((src, 1 - cur_axis))
        elif cur.target is _tracing_ops._new_var:
            src = cur.args[0]
            if isinstance(src, torch.fx.Node):
                stack.append((src, cur_axis))
        elif cur.target is creation_ops.full:
            continue
        elif cur.target in ELEMENTWISE_SLICE_TARGETS:
            for arg in cur.args:
                if isinstance(arg, torch.fx.Node) and (
                    arg in stop_nodes
                    or not is_broadcast_invariant_along(env, arg, cur_axis)
                ):
                    stack.append((arg, cur_axis))
    return loads


def loads_safe_to_relocate_to(
    graph: torch.fx.Graph,
    loads: Sequence[torch.fx.Node],
    target_node: torch.fx.Node,
    allowed_impure: Collection[torch.fx.Node],
) -> bool:
    """Return True if every load in ``loads`` appears before ``target_node``
    with no disallowed impure ops between the load and ``target_node``.
    """
    for ld in loads:
        if ld is target_node:
            continue
        if has_intervening_impure_ops(graph, ld, target_node, allowed_impure):
            return False
    return True


def store_operands_dominate(
    node_pos: Mapping[torch.fx.Node, int],
    store_node: torch.fx.Node,
    target_node: torch.fx.Node,
    chain_nodes: Collection[torch.fx.Node],
) -> bool:
    """Return True if every index node and non-chain operand of ``store_node``
    (excluding a lazy ``_host_tensor`` base, which can be recreated) dominates
    ``target_node``.
    """
    target_idx = node_pos[target_node]
    index = cast("Sequence[object]", store_node.args[1])
    for idx in index:
        if (
            isinstance(idx, torch.fx.Node)
            and node_pos.get(idx, target_idx) >= target_idx
        ):
            return False
        if isinstance(idx, slice):
            for bound in (idx.start, idx.stop, idx.step):
                if (
                    isinstance(bound, torch.fx.Node)
                    and node_pos.get(bound, target_idx) >= target_idx
                ):
                    return False
    seen: set[torch.fx.Node] = set()
    stack: list[torch.fx.Node] = [cast("torch.fx.Node", store_node.args[2])]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        if cur in chain_nodes:
            for arg in cur.args:
                if isinstance(arg, torch.fx.Node):
                    stack.append(arg)
            for arg in cur.kwargs.values():
                if isinstance(arg, torch.fx.Node):
                    stack.append(arg)
        elif node_pos.get(cur, target_idx) >= target_idx:
            return False
    return True


def is_fresh_non_aliasing_host_tensor(
    func: HostFunction | None,
    device_ir: DeviceIR,
    host_tensor_name: str,
    allowed_store_node: torch.fx.Node,
) -> bool:
    """Return True iff ``host_tensor_name`` is allocated freshly inside ``func``,
    never aliased or mutated on the host, and used in ``device_ir`` exclusively
    as the target of ``allowed_store_node``.
    """
    if func is None:
        return False
    param_names = (
        {a.arg for a in func.args.posonlyargs}
        | {a.arg for a in func.args.args}
        | {a.arg for a in func.args.kwonlyargs}
    )
    if func.args.vararg is not None:
        param_names.add(func.args.vararg.arg)
    if func.args.kwarg is not None:
        param_names.add(func.args.kwarg.arg)
    if host_tensor_name in param_names:
        return False

    def _mentions_name(tree: ast.AST) -> bool:
        return any(
            isinstance(n, ast.Name) and n.id == host_tensor_name for n in ast.walk(tree)
        )

    alloc_count = 0
    seen_device_loop = False
    for stmt in func.body:
        if (
            isinstance(stmt, ast.For)
            and isinstance(stmt, ExtendedAST)
            and stmt._loop_type is LoopType.GRID
        ):
            seen_device_loop = True
            continue
        if isinstance(stmt, ast.Return) and seen_device_loop:
            val = stmt.value
            if val is None:
                continue
            if isinstance(val, ast.Name) and val.id == host_tensor_name:
                continue
            if isinstance(val, ast.Tuple) and all(
                (isinstance(e, ast.Name) and e.id == host_tensor_name)
                or not _mentions_name(e)
                for e in val.elts
            ):
                continue
            if _mentions_name(stmt):
                return False
            continue
        if (
            not seen_device_loop
            and isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == host_tensor_name
        ):
            if not isinstance(stmt.value, ast.Call):
                return False
            call_fn = stmt.value.func
            if not (
                isinstance(call_fn, ast.Attribute)
                and isinstance(call_fn.value, ast.Name)
                and call_fn.value.id == "torch"
                and call_fn.attr in _FRESH_ALLOC_FUNCS
            ):
                return False
            if any(kw.arg is None or kw.arg == "out" for kw in stmt.value.keywords):
                return False
            if _mentions_name(stmt.value):
                return False
            alloc_count += 1
            continue
        if _mentions_name(stmt):
            return False
    if alloc_count != 1:
        return False

    from ..device_ir import HelperFunctionGraphInfo

    reachable = reachable_graph_infos(device_ir)
    reachable_ids = {g.graph_id for g in reachable}
    graphs_to_scan = [
        *reachable,
        *(
            g
            for g in device_ir.graphs
            if g.graph_id not in reachable_ids
            and isinstance(g, HelperFunctionGraphInfo)
        ),
    ]
    found_store_ref = False
    for ginfo in graphs_to_scan:
        for node in ginfo.graph.nodes:
            if (
                node.op == "call_function"
                and node.target is _tracing_ops._host_tensor
                and node.args
                and node.args[0] == host_tensor_name
            ):
                if not node.users:
                    continue
                for user in node.users:
                    if user is allowed_store_node and user.args[0] is node:
                        found_store_ref = True
                    else:
                        return False
    return found_store_ref
