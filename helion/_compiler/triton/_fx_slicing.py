"""Static FX slicing, memory-slot preservation and dependency checks for Triton."""

from __future__ import annotations

import ast
import dataclasses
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
from ..device_ir import MEMORY_OP_FACT_META
from ..epilogue_subtiling import _PYTHON_POINTWISE_TARGETS
from ..fx_side_effects import is_impure_node
from ..indexing_strategy import SLICE_RDIM_BLOCK_IDS_META
from ..indexing_strategy import value_dim_positions
from ..loop_dependency_checker import _is_fresh_allocation
from ..utils import compute_slice_size
from ..utils import indexed_dims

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


def dim_hint(env: CompileEnvironment, dim: object) -> int | None:
    if isinstance(dim, int):
        return dim
    if isinstance(dim, torch.SymInt):
        bid = env.get_block_id(dim)
        if bid is not None:
            bs = env.block_sizes[bid]
            if bs.reduction:
                return concrete_int(env, bs.size)
            try:
                return int(env.config_spec.block_sizes.block_id_lookup(bid).size_hint)
            except KeyError:
                return concrete_int(env, bs.size)
        val = concrete_int(env, dim)
        if val is not None:
            return val
        return env.size_hint(dim)
    return None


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
    for key in (
        "location",
        "stack_trace",
        "source_fn_stack",
        "nn_module_stack",
        MEMORY_OP_FACT_META,
        MEMORY_OP_SLOT_OVERRIDE_META,
    ):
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


def is_sliceable_elementwise(node: torch.fx.Node) -> bool:
    """Can this operation be cloned per slice? Callers check axes and broadcasting."""
    if node.op != "call_function" or node_tensor_val(node) is None:
        return False
    target = node.target
    # These casts can alias their input when the dtype already matches.
    if target in _PYTHON_POINTWISE_TARGETS or target in (
        _tracing_ops._mask_to,
        torch.ops.aten.to.dtype,
        torch.ops.aten.to.dtype_layout,
    ):
        return True
    if (
        not isinstance(target, torch._ops.OpOverload)
        or torch.Tag.pointwise not in target.tags
    ):
        return False
    schema = target._schema
    return (
        not schema.is_mutable
        and len(schema.returns) == 1
        and schema.returns[0].alias_info is None
        and not is_impure_node(node)
    )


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
    # Index expressions can consume and produce different numbers of axes.
    # Only a slice (not a tensor index or an inserted axis) can be split.
    if any(isinstance(k, torch.fx.Node) and "val" not in k.meta for k in index):
        return None
    positions = value_dim_positions(index)
    if not -len(positions) <= logical_axis < len(positions):
        return None
    pos = positions[logical_axis]
    idx = index[pos]
    if not isinstance(idx, slice) or idx.step not in (None, 1):
        return None
    dim = indexed_dims(tensor.ndim, index)[pos]
    if dim is None or dim >= tensor.ndim:
        return None
    start_base = 0 if idx.start is None else idx.start
    if not isinstance(start_base, int) or start_base < 0:
        return None
    dim_size = tensor.size(dim)
    stop_bound = concrete_int(env, dim_size) if idx.stop is None else idx.stop
    if not isinstance(stop_bound, int) or stop_bound - start_base != full_d:
        return None
    if concrete_int(env, compute_slice_size(idx, dim_size)) != full_d:
        return None
    return pos, start_base


_SliceKey = tuple[torch.fx.Node, int]


@dataclasses.dataclass(frozen=True)
class _SliceStep:
    key: _SliceKey
    inputs: tuple[tuple[int, _SliceKey], ...] = ()
    load_slice: tuple[int, int] | None = None
    substitute: bool = False


@dataclasses.dataclass(frozen=True)
class SlicePlan:
    """Steps in dependency order, valid only for the FX graph being matched."""

    steps: tuple[_SliceStep, ...]

    @property
    def root(self) -> torch.fx.Node:
        return self.steps[-1].key[0]

    @property
    def axis(self) -> int:
        return self.steps[-1].key[1]

    @property
    def loads(self) -> tuple[torch.fx.Node, ...]:
        return tuple(step.key[0] for step in self.steps if step.load_slice is not None)

    @property
    def substitutions(self) -> frozenset[torch.fx.Node]:
        return frozenset(step.key[0] for step in self.steps if step.substitute)

    @property
    def elementwise_region(self) -> set[torch.fx.Node]:
        """Include boundary nodes, but not their inputs or substituted values."""
        pending = {self.steps[-1].key}
        region: set[torch.fx.Node] = set()
        for step in reversed(self.steps):
            if step.key not in pending or step.substitute:
                continue
            node = step.key[0]
            region.add(node)
            if is_sliceable_elementwise(node):
                pending.update(key for _, key in step.inputs)
        return region

    def emit(
        self,
        env: CompileEnvironment,
        start: int,
        stop: int,
        rdim: BlockSizeInfo,
        sliced_map: Mapping[torch.fx.Node, torch.fx.Node],
        cache: dict[_SliceKey, torch.fx.Node],
    ) -> torch.fx.Node:
        """Emit one piece, sharing clones only within the same piece and insertion site."""
        for step in self.steps:
            node, axis = step.key
            if step.substitute:
                cache[step.key] = sliced_map[node]
                continue
            if step.key in cache:
                continue
            args: list[object] = list(node.args)
            for pos, key in step.inputs:
                args[pos] = cache[key]
            if step.load_slice is not None:
                pos, base = step.load_slice
                index = list(cast("Sequence[object]", node.args[1]))
                index[pos] = slice(base + start, base + stop)
                args[1] = index
            elif node.target is creation_ops.full:
                shape = list(cast("Sequence[object]", node.args[0]))
                shape[axis] = stop - start
                args[0] = shape
            clone = call_fx_function(
                node.graph, node.target, tuple(args), dict(node.kwargs)
            )
            val = node_tensor_val(node)
            assert val is not None
            clone.meta = copy_node_meta(
                node, replace_shape_dim(env, val, axis, rdim.var)
            )
            if step.load_slice is not None:
                clone.meta[SLICE_RDIM_BLOCK_IDS_META] = {
                    **node.meta.get(SLICE_RDIM_BLOCK_IDS_META, {}),
                    step.load_slice[0]: rdim.block_id,
                }
            cache[step.key] = clone
        return cache[self.steps[-1].key]


def analyze_slice(
    env: CompileEnvironment,
    root: torch.fx.Node,
    axis: int,
    full_d: int,
    already_sliced: Collection[torch.fx.Node] = (),
    *,
    sliced_axis: int | None = None,
    pointwise_until: object | None = None,
) -> SlicePlan | None:
    """Plan a 2D slice without changing the graph or crossing pre-sliced inputs.

    With ``pointwise_until``, also substitute nodes of that target and only
    accept pointwise steps leading to the substitutions.
    """
    if sliced_axis is None:
        sliced_axis = axis

    def plan_step(key: _SliceKey) -> _SliceStep | None:
        node, dim = key
        if node in already_sliced or (
            pointwise_until is not None and node.target is pointwise_until
        ):
            # A transpose can change the requested axis even for a square tensor.
            if dim != sliced_axis:
                return None
            return _SliceStep(key, substitute=True)
        val = node_tensor_val(node)
        if (
            node.op != "call_function"
            or val is None
            or val.ndim != 2
            or concrete_int(env, val.size(dim)) != full_d
        ):
            return None

        inputs: list[tuple[int, _SliceKey]] = []
        load_slice = None
        if pointwise_until is not None and not is_sliceable_elementwise(node):
            return None
        if node.target is memory_ops.load:
            tensor = node_tensor_val(node.args[0])
            index = node.args[1]
            mask = node.args[2] if len(node.args) > 2 else None
            if (
                tensor is None
                or not isinstance(index, (list, tuple))
                or not is_broadcast_invariant_along(env, mask, dim)
            ):
                return None
            load_slice = map_logical_axis_to_subscript_slice(
                env, tensor, index, dim, full_d
            )
            if load_slice is None:
                return None
        elif node.target is creation_ops.full:
            shape, fill = node.args[:2]
            if (
                not isinstance(shape, (list, tuple))
                or len(shape) != 2
                or node_tensor_val(fill) is not None
            ):
                return None
        elif node.target is _tracing_ops._new_var or is_transpose_2d(node):
            src = node.args[0]
            src_dim = dim if node.target is _tracing_ops._new_var else 1 - dim
            if not isinstance(src, torch.fx.Node):
                return None
            inputs.append((0, (src, src_dim)))
        elif is_sliceable_elementwise(node):
            if any(
                isinstance(v, torch.fx.Node)
                and (
                    v in already_sliced or not is_broadcast_invariant_along(env, v, dim)
                )
                for v in node.kwargs.values()
            ):
                return None
            for pos, arg in enumerate(node.args):
                if not isinstance(arg, torch.fx.Node):
                    continue
                if arg not in already_sliced and is_broadcast_invariant_along(
                    env, arg, dim
                ):
                    continue
                inputs.append((pos, (arg, dim)))
        else:
            return None
        return _SliceStep(key, tuple(inputs), load_slice)

    # Postorder without Python recursion: finish each step only after its
    # inputs. A shared input can be requested on more than one axis.
    steps: dict[_SliceKey, _SliceStep] = {}
    visiting: set[_SliceKey] = set()
    pending: list[_SliceKey | _SliceStep] = [(root, axis)]
    while pending:
        item = pending.pop()
        if isinstance(item, _SliceStep):
            visiting.remove(item.key)
            steps[item.key] = item
            continue
        if item in steps:
            continue
        if item in visiting:
            return None
        step = plan_step(item)
        if step is None:
            return None
        visiting.add(item)
        pending.append(step)
        pending.extend(key for _, key in reversed(step.inputs))
    return SlicePlan(tuple(steps.values()))


def can_slice_elementwise_step(
    env: CompileEnvironment,
    node: torch.fx.Node,
    axis: int,
    full_d: int,
    already_sliced: Collection[torch.fx.Node],
    *,
    sliced_axis: int | None = None,
) -> bool:
    return (
        is_sliceable_elementwise(node)
        and analyze_slice(
            env, node, axis, full_d, already_sliced, sliced_axis=sliced_axis
        )
        is not None
    )


@dataclasses.dataclass(frozen=True)
class StorePlan:
    node: torch.fx.Node
    value: SlicePlan
    slice_pos: int
    start_base: int

    def emit_pieces(
        self,
        env: CompileEnvironment,
        rdim: BlockSizeInfo,
        pieces: Iterable[tuple[int, int, Mapping[torch.fx.Node, torch.fx.Node]]],
    ) -> None:
        # The destination may overlap inputs of a later piece. Preserve
        # the original store's read-before-write ordering across all pieces.
        values = [
            (start, stop, self.value.emit(env, start, stop, rdim, state, {}))
            for start, stop, state in pieces
        ]
        for start, stop, value in values:
            self.emit(start, stop, rdim, value)

    def emit(
        self,
        start: int,
        stop: int,
        rdim: BlockSizeInfo,
        value: torch.fx.Node,
        *,
        tensor_override: torch.fx.Node | None = None,
    ) -> torch.fx.Node:
        index = list(cast("Sequence[object]", self.node.args[1]))
        index[self.slice_pos] = slice(self.start_base + start, self.start_base + stop)
        tensor = tensor_override if tensor_override is not None else self.node.args[0]
        store = call_fx_function(
            self.node.graph, memory_ops.store, (tensor, index, value, None)
        )
        store.meta = copy_node_meta(self.node, None)
        store.meta[SLICE_RDIM_BLOCK_IDS_META] = {
            **self.node.meta.get(SLICE_RDIM_BLOCK_IDS_META, {}),
            self.slice_pos: rdim.block_id,
        }
        return store


def analyze_store(
    env: CompileEnvironment,
    store_node: torch.fx.Node,
    axis: int,
    full_d: int,
    already_sliced: Collection[torch.fx.Node] = (),
) -> StorePlan | None:
    """Plan both the sliced value and its destination subscript."""
    if store_node.op != "call_function" or store_node.target is not memory_ops.store:
        return None
    if len(store_node.args) < 3:
        return None
    extra_mask = store_node.args[3] if len(store_node.args) > 3 else None
    if extra_mask is not None:
        return None
    tval = node_tensor_val(store_node.args[0])
    index = store_node.args[1]
    source = store_node.args[2]
    val = node_tensor_val(source)
    if (
        tval is None
        or not isinstance(source, torch.fx.Node)
        or val is None
        or val.ndim != 2
        or not isinstance(index, (list, tuple))
    ):
        return None
    if concrete_int(env, val.size(axis)) != full_d:
        return None
    # Stores broadcast the value against the trailing destination axes.
    dest = map_logical_axis_to_subscript_slice(
        env, tval, index, axis - val.ndim, full_d
    )
    if dest is None:
        return None
    value = analyze_slice(env, source, axis, full_d, already_sliced)
    return StorePlan(store_node, value, *dest) if value is not None else None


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
    env: CompileEnvironment,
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
    tensor = node_tensor_val(allowed_store_node.args[0])
    if tensor is None or not env.allocation_is_non_overlapping(tensor):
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
            # A no-op conversion can return another name's fresh allocation.
            if not isinstance(stmt.value, ast.Call) or not _is_fresh_allocation(
                stmt.value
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
