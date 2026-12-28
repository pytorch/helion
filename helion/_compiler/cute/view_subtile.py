"""Attach local coordinates to views that split one tiled dimension.

A user-written ``val.view(..., D // F, F)`` turns a tile dimension ``D``
distributed over one thread axis into two logical dimensions. Those new
dimensions carry no intrinsic block id, so without metadata ``hl.split``'s
CuTe lowering cannot tell which pair element a thread holds. A matching
``hl.join`` also needs the minor coordinate to select the reconstructed
element.

This pass records ``{block_id, divisor, modulus}`` mappings that
``cute_reshape._subtile_coord_expr`` expands into block-local coordinates,
and carries them through the permute/unsqueeze/expand/cast views that may
sit between the split view and ``hl.split`` (and after ``hl.join``). It is a
no-op unless one tiled dimension is split exactly.
"""

from __future__ import annotations

from itertools import starmap
import math
import operator
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import sympy
import torch
from torch.utils._sympy.functions import FloorDiv

from ... import exc
from ...language import memory_ops
from ...language._tracing_ops import _mask_to
from ...language.matmul_ops import dot_scaled
from ...language.view_ops import join as hl_join
from ...language.view_ops import split as hl_split
from ...language.view_ops import subscript as hl_subscript
from ..compile_environment import CompileEnvironment
from ..indexing_strategy import is_block_size_index
from ..rebound_dims import operand_positions
from ..rebound_dims import rebound_consumer_dims
from ..rebound_dims import rebound_operands
from ..rebound_dims import tensor_dim_block_ids
from ..reduction_strategy import PersistentReductionStrategy
from ..reduction_strategy import ReductionStrategy
from .cute_reshape import CUTE_DIM_LOCAL_COORD_META
from .cute_reshape import _resolve_dim_block_id
from .cute_reshape import _resolve_tile_extent

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence
    from typing import Any

    from ...autotuner.block_id_sequence import BlockIdSequence
    from ...runtime.config import Config
    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST
    from ..helper_function import CodegenInterface
    from ..tile_strategy import TileStrategy

_VIEW_TARGETS = (
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default,
)

# Views and casts that keep every thread's element in place; split-view
# coordinates propagate through them (reordered or padded with ``None``).
_PASS_THROUGH_TARGETS = (
    torch.ops.aten.permute.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.clone.default,
    torch.ops.aten._to_copy.default,
    torch.ops.prims.convert_element_type.default,
)


def annotate_view_subtiles(
    graphs: list[GraphInfo], config: Config, *, generic: bool = False
) -> dict[torch.fx.Node, int]:
    """Annotate split-view coordinates and identify the owning output lanes."""
    owners: dict[torch.fx.Node, int] = {}
    env = CompileEnvironment.current()
    for graph_info in graphs:
        for node in graph_info.graph.nodes:
            if node.op != "call_function" or CUTE_DIM_LOCAL_COORD_META in node.meta:
                continue
            meta: list[object | None] | None = None
            if is_noop_view(node):
                meta = _source_coord_meta(node)
            elif node.target in _VIEW_TARGETS and _feeds_split(node):
                meta = _split_subtile_coord_meta(
                    node, env, config, graphs, generic, owners
                )
            elif node.target is torch.ops.aten.stack.default:
                meta = _stack_coord_meta(node)
            elif node.target in _PASS_THROUGH_TARGETS:
                meta = _propagated_coord_meta(node)
            elif node.target is operator.getitem:
                meta = _split_output_coord_meta(node)
            elif node.target is hl_join:
                meta = _join_subtile_coord_meta(node)
            elif node.target is hl_subscript:
                meta = _subscript_coord_meta(node)
            else:
                meta = _pointwise_coord_meta(node)
            if meta is not None:
                node.meta[CUTE_DIM_LOCAL_COORD_META] = meta
    return owners


def _feeds_split(node: torch.fx.Node) -> bool:
    for user in node.users:
        if user.op != "call_function":
            continue
        if user.target is hl_split:
            return True
        if (
            user.target in _PASS_THROUGH_TARGETS or is_noop_view(user)
        ) and _feeds_split(user):
            return True
    return False


def is_noop_view(node: torch.fx.Node) -> bool:
    """A view to the shape its input already has.

    ``torch.unbind`` reshapes its input to put a literal 2 at the unbound dim
    (``view_ops._torch_unbind``); every thread keeps its element.
    """
    if node.op != "call_function" or node.target not in _VIEW_TARGETS:
        return False
    source = node.args[0] if node.args else None
    value = node.meta.get("val")
    source_value = source.meta.get("val") if isinstance(source, torch.fx.Node) else None
    if not isinstance(value, torch.Tensor) or not isinstance(
        source_value, torch.Tensor
    ):
        return False
    env = CompileEnvironment.current()
    return value.ndim == source_value.ndim and all(
        starmap(env.known_equal, zip(value.shape, source_value.shape, strict=True))
    )


def unbound_stack(split_input: torch.fx.Node) -> torch.fx.Node | None:
    """The ``torch.stack`` an ``hl.split`` unbinds along its stacked dim.

    ``torch.unbind(torch.stack((a, b), d), d)`` lowers to a permute moving
    ``d`` last (and a no-op view) feeding ``hl.split``, which then is just
    ``(a, b)``.  Returns the stack when the views between it and the split
    move exactly its stacked dim to the end.
    """
    value = split_input.meta.get("val")
    if not isinstance(value, torch.Tensor):
        return None
    perm = list(range(value.ndim))
    node = split_input
    while node.op == "call_function":
        if node.target is torch.ops.aten.permute.default:
            dims = node.args[1]
            assert isinstance(dims, (list, tuple))
            perm = [cast("int", dims[position]) for position in perm]
        elif not is_noop_view(node):
            break
        source = node.args[0]
        assert isinstance(source, torch.fx.Node)
        node = source
    if node.target is not torch.ops.aten.stack.default:
        return None
    tensors = node.args[0]
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
    if not isinstance(tensors, (list, tuple)) or len(tensors) != 2:
        return None
    assert isinstance(dim, int)
    dim %= value.ndim
    if perm != [*(d for d in range(value.ndim) if d != dim), dim]:
        return None
    return node


def _source_coord_meta(node: torch.fx.Node) -> list[object | None] | None:
    source = node.args[0] if node.args else None
    if not isinstance(source, torch.fx.Node):
        return None
    meta = source.meta.get(CUTE_DIM_LOCAL_COORD_META)
    return [*meta] if isinstance(meta, (list, tuple)) else None


def _propagated_coord_meta(node: torch.fx.Node) -> list[object | None] | None:
    """Carry split-view coordinates through a pass-through view or cast."""
    meta = _source_coord_meta(node)
    if meta is None:
        return None
    if node.target is torch.ops.aten.permute.default:
        dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dims")
        if not isinstance(dims, (list, tuple)):
            return None
        perm = [dim for dim in dims if isinstance(dim, int)]
        if len(perm) != len(dims) or len(perm) != len(meta):
            return None
        return [meta[dim] for dim in perm]
    if node.target is torch.ops.aten.unsqueeze.default:
        dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
        if not isinstance(dim, int):
            return None
        dim %= len(meta) + 1
        return [*meta[:dim], None, *meta[dim:]]
    if node.target is torch.ops.aten.expand.default:
        value = node.meta.get("val")
        source = cast("torch.fx.Node", node.args[0]).meta.get("val")
        if (
            not isinstance(value, torch.Tensor)
            or not isinstance(source, torch.Tensor)
            or value.ndim < len(meta)
        ):
            return None
        lead = value.ndim - len(meta)
        return [
            *([None] * lead),
            *_unwidened(meta, source.shape, value.shape[lead:]),
        ]
    return meta


def _unwidened(
    meta: Sequence[object | None],
    sizes: Sequence[int | torch.SymInt],
    result_sizes: Sequence[int | torch.SymInt],
) -> list[object | None]:
    """``meta`` without the coordinates of the dims a broadcast widens.

    Such a dim has one element, which every thread of the block holds: in
    the result it stands at every position of the wider dim, so the result's
    dim is no dim of the view and is addressed like any other.  Kept, the
    coordinate (always 0) would address the wider dim: a store through
    ``:`` wrote every element of it at 0.
    """
    return [
        None if _widened(size, result_size) else info
        for info, size, result_size in zip(meta, sizes, result_sizes, strict=True)
    ]


def _widened(size: int | torch.SymInt, result_size: int | torch.SymInt) -> bool:
    """Whether a dim of ``size`` is broadcast to ``result_size``: it has one
    element and the result's dim is not known to have one."""
    env = CompileEnvironment.current()
    return env.known_equal(size, 1) and not env.known_equal(result_size, 1)


def _stack_coord_meta(node: torch.fx.Node) -> list[object | None] | None:
    """A stack of operands with one set of coordinates keeps them; the new
    dim has none."""
    tensors = node.args[0] if node.args else None
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
    value = node.meta.get("val")
    if (
        not isinstance(tensors, (list, tuple))
        or not isinstance(dim, int)
        or not isinstance(value, torch.Tensor)
    ):
        return None
    metas = [
        tensor.meta.get(CUTE_DIM_LOCAL_COORD_META)
        if isinstance(tensor, torch.fx.Node)
        else None
        for tensor in tensors
    ]
    meta = metas[0]
    if not isinstance(meta, (list, tuple)) or any(other != meta for other in metas):
        return None
    dim %= value.ndim
    return [*meta[:dim], None, *meta[dim:]]


def _subscript_coord_meta(node: torch.fx.Node) -> list[object | None] | None:
    """``hl.subscript`` with ``None`` and ``:`` entries is a series of unsqueezes."""
    meta = _source_coord_meta(node)
    index = node.args[1] if len(node.args) > 1 else None
    if meta is None or not isinstance(index, (list, tuple)):
        return None
    source = iter(meta)
    result: list[object | None] = []
    for entry in index:
        if entry is None:
            result.append(None)
        elif isinstance(entry, slice) and entry == slice(None):
            result.append(next(source, None))
        else:
            return None
    return [*result, *source]


def split_result_layout(meta: list[object | None]) -> list[object | None]:
    """Assign the twofold split's results adjacent lanes of their source axis.

    A multi-factor view can permute a middle digit of the original index to
    the trailing pair axis. Shared-memory exchange reindexes the read so the
    remaining digits describe the contiguous logical half-block index.
    """
    pair = meta[-1]
    if not isinstance(pair, dict) or pair.get("modulus") != 2:
        return meta
    parts = pair.get("split_factors")
    if not isinstance(parts, int):
        return meta
    positions = [
        i
        for i, info in enumerate(meta)
        if isinstance(info, dict)
        and info.get("block_id") == pair.get("block_id")
        and info.get("split_factors") == parts
    ]
    if len(positions) != parts:
        return meta
    result = [*meta]
    divisor = 1
    for position in reversed(positions):
        info = meta[position]
        assert isinstance(info, dict) and isinstance(info["modulus"], int)
        result[position] = {**info, "divisor": divisor}
        divisor *= info["modulus"]
    return result


def _split_output_coord_meta(node: torch.fx.Node) -> list[object | None] | None:
    """``hl.split`` outputs keep the input's coordinates minus the pair dim."""
    split_node = node.args[0] if node.args else None
    if not isinstance(split_node, torch.fx.Node) or split_node.target is not hl_split:
        return None
    meta = _source_coord_meta(split_node)
    if meta is None or not meta:
        return None
    return split_result_layout(meta)[:-1]


def _pointwise_coord_meta(node: torch.fx.Node) -> list[object | None] | None:
    """A per-thread element-wise op keeps the coordinates of its operands.

    Each dim takes the coordinates of the same-rank operands that carry them
    there (``check_view_coord_consumers`` refuses operands that would meet a
    split-view dim with another coordinate), so stores address a split
    output, or arithmetic on it, at the coordinate the thread actually holds.
    A dim of one element that the op broadcasts against a wider operand
    brings none (``_unwidened``).
    """
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor):
        return None
    from ..inductor_lowering import PointwiseLowering

    if node.target is not torch.ops.aten.where.self and not isinstance(
        node.meta.get("lowering"), PointwiseLowering
    ):
        return None
    result: list[object | None] = [None] * value.ndim
    for input_node in node.all_input_nodes:
        input_value = input_node.meta.get("val")
        meta = input_node.meta.get(CUTE_DIM_LOCAL_COORD_META)
        if (
            not isinstance(input_value, torch.Tensor)
            or input_value.ndim != value.ndim
            or not isinstance(meta, (list, tuple))
        ):
            continue
        # An operand's dim that the op broadcasts brings no coordinate.
        kept = _unwidened(meta, input_value.shape, value.shape)
        for dim, info in enumerate(kept):
            if not isinstance(info, dict):
                continue
            if result[dim] is None:
                result[dim] = info
            elif result[dim] != info:
                return None
    if not any(isinstance(info, dict) for info in result):
        return None
    return result


def _dim_block_id(env: CompileEnvironment, size: int | torch.SymInt) -> int | None:
    """Block id owning a tile dim.

    A static full-slice extent (``x[tile, :]``) is not a block symbol; like
    load addressing, map it to the unique reduction dim of that size.
    """
    block_id = env.get_block_id(size)
    if block_id is not None:
        return block_id
    candidates = [
        info.block_id
        for info in env.block_sizes
        if info.reduction
        and isinstance(info.size, (int, torch.SymInt))
        and env.known_equal(info.size, size)
    ]
    return candidates[0] if len(candidates) == 1 else None


def _compressed_split_store(
    graphs: list[GraphInfo], split: torch.fx.Node, size: object
) -> torch.fx.Node | None:
    """A single ordinary output store of the compressed axis, with no other effect."""
    from ..device_function import DeviceFunction
    from ..device_ir import RootGraphInfo
    from ..inductor_lowering import PointwiseLowering
    from ..literal_dims import MATMUL_TARGETS
    from .analysis.specialized_mma import _kernel_specialized_mma_impl
    from .cute_mma import _host_tensor_loads_and_stores
    from .cute_mma import _index_reach_limit
    from .cute_mma import _trace_constant
    from .cute_mma import write_beside_collective_matmul
    from .radix_store import _injective
    from .view_ops import _host_tensor_node

    if not isinstance(size, torch.SymInt):
        return None
    df = DeviceFunction.current()
    roots = [graph.graph for graph in graphs if isinstance(graph, RootGraphInfo)]
    if (
        roots != [split.graph]
        or _kernel_specialized_mma_impl(df, config=df.config) is not None
    ):
        # The fragment and worklist epilogues own their existing stores.
        # This exchange describes an ordinary, single-root scalar kernel.
        return None
    pending = [*split.users]
    seen: set[torch.fx.Node] = set()
    stores = []
    while pending:
        use = pending.pop()
        if use in seen:
            continue
        seen.add(use)
        if use.target is memory_ops.store:
            if len(use.args) < 3 or not isinstance(use.args[2], torch.fx.Node):
                return None
            stores.append(use)
        elif (
            use.target in _VIEW_TARGETS
            or use.target in _PASS_THROUGH_TARGETS
            or (
                use.target is operator.getitem
                or isinstance(use.meta.get("lowering"), PointwiseLowering)
            )
        ):
            pending.extend(use.users)
        else:
            return None
    if len(stores) != 1 or write_beside_collective_matmul(graphs, stores) is not None:
        return None
    env = CompileEnvironment.current()
    limit = _index_reach_limit(env)
    for graph in graphs:
        for access in graph.graph.nodes:
            if access.target is dot_scaled:
                # Its scale reads are implicit and have their own addressing.
                return None
            if access.target not in (memory_ops.load, memory_ops.store):
                continue
            if access.target is memory_ops.store and access is not stores[0]:
                return None
            indices = access.args[1]
            if not isinstance(indices, (list, tuple)) or any(
                isinstance(index, slice) and index != slice(None) for index in indices
            ):
                return None
            base = _host_tensor_node(access.args[0])
            tensor = base.meta.get("val") if base is not None else None
            if not isinstance(tensor, torch.Tensor):
                # A device-supplied pointer is not a tensor the entry can
                # compare with the destination.
                return None
            if any(_trace_constant(env, stride) is None for stride in tensor.stride()):
                return None
            if limit is not None and any(
                (extent := _trace_constant(env, dim)) is None or extent > limit
                for dim in tensor.shape
            ):
                # Stride products use 64 bits. The source's logical indices
                # still use the configured index type.
                return None
    contractions = MATMUL_TARGETS | {torch.ops.aten.bmm.dtype}
    if (
        sum(n.target in contractions for graph in graphs for n in graph.graph.nodes)
        != 1
    ):
        # The single-store exchange has no proof for a second contraction
        # sharing its tile layout or writing the same staged values.
        return None
    store = stores[0]
    output_node, _, value_node = store.args[:3]
    if not isinstance(output_node, torch.fx.Node) or not isinstance(
        value_node, torch.fx.Node
    ):
        return None
    output = output_node.meta.get("val")
    if not isinstance(output, torch.Tensor):
        return None
    reads, writes = _host_tensor_loads_and_stores(df.codegen)
    output_origins = set(env.tensor_storage_alternatives(output))

    def self_read(tensor: torch.Tensor) -> bool:
        if df.tensor_arg(tensor).name == df.tensor_arg(output).name:
            return True
        # Two caller arguments can be disjoint on a later call. A view
        # made by the kernel retains its owner's storage on that call.
        if (
            env.tensor_input_source(tensor) is not None
            and env.tensor_input_source(output) is not None
        ):
            return False
        return not output_origins.isdisjoint(env.tensor_storage_alternatives(tensor))

    if (
        len(writes) != 1
        or writes[0][0] is not store
        or any(self_read(tensor) for _, tensor in reads)
    ):
        # A destination also used as input needs a per-element independence
        # proof. Reject it here instead of constructing an impossible guard.
        return None
    modes = []
    for output_size, stride in zip(output.shape, output.stride(), strict=True):
        extent = _trace_constant(env, output_size)
        step = _trace_constant(env, stride)
        if extent is None or step is None or (extent > 1 and step <= 0):
            return None
        modes.append((extent, step))
    if not _injective(modes):
        return None
    value = value_node.meta["val"]
    if not isinstance(value, torch.Tensor) or not any(
        isinstance(dim, torch.SymInt) and dim.node.expr == FloorDiv(size.node.expr, 2)
        for dim in value.shape
    ):
        return None
    return store


def _split_subtile_coord_meta(
    node: torch.fx.Node,
    env: CompileEnvironment,
    config: Config,
    graphs: list[GraphInfo],
    generic: bool,
    owners: dict[torch.fx.Node, int],
) -> list[object | None] | None:
    """Express the factors of a split tiled dimension in its original coordinate."""
    from .cute_reshape import _get_tile_shape
    from .cute_reshape import thread_moving_split

    output_val = node.meta.get("val")
    source = node.args[0] if node.args else None
    if not isinstance(source, torch.fx.Node):
        return None
    input_val = source.meta.get("val")
    if not isinstance(output_val, torch.Tensor) or not isinstance(
        input_val, torch.Tensor
    ):
        return None
    factors = output_val.ndim - input_val.ndim + 1
    if factors < 2 or (factors > 2 and (not generic or not env.settings.static_shapes)):
        return None

    input_shape = _get_tile_shape(input_val, env, config)
    output_shape = _get_tile_shape(output_val, env, config)
    source_meta = source.meta.get(CUTE_DIM_LOCAL_COORD_META)
    input_meta = (
        [*source_meta]
        if isinstance(source_meta, (list, tuple)) and len(source_meta) == input_val.ndim
        else [None] * input_val.ndim
    )
    for dim, input_extent in enumerate(input_shape):
        if (
            input_shape[:dim] != output_shape[:dim]
            or input_shape[dim + 1 :] != output_shape[dim + factors :]
        ):
            continue
        extents = output_shape[dim : dim + factors]
        if min(extents) < 1 or extents[-1] < 2 or math.prod(extents) != input_extent:
            continue

        old_coord = input_meta[dim]
        if isinstance(old_coord, dict) and isinstance(old_coord.get("block_id"), int):
            block_id = old_coord["block_id"]
            divisor = old_coord.get("divisor", 1)
            if not isinstance(divisor, int):
                continue
        else:
            block_id = _dim_block_id(env, input_val.shape[dim])
            divisor = 1
        if block_id is None or env.is_jagged_tile(block_id):
            continue
        block_size = env.block_sizes[block_id].from_config(config)
        if not isinstance(block_size, int) or block_size % input_extent:
            continue

        if factors > 2:
            if old_coord is not None or input_extent != block_size:
                continue
            split = thread_moving_split(node)
            if split is None:
                continue
            owner = _compressed_split_store(graphs, split, input_val.shape[dim])
            if owner is None or (owner in owners and owners[owner] != block_id):
                continue
            owners[owner] = block_id
        factor_coords = []
        for extent in reversed(extents):
            digit = {"block_id": block_id, "divisor": divisor, "modulus": extent}
            if factors > 2:
                digit["split_factors"] = factors
            factor_coords.append(digit)
            divisor *= extent
        return [*input_meta[:dim], *reversed(factor_coords), *input_meta[dim + 1 :]]
    return None


def _join_subtile_coord_meta(node: torch.fx.Node) -> list[object | None] | None:
    """Recover the split input's coordinates when ``join`` rebuilds its shape."""
    output_val = node.meta.get("val")
    sources = node.args[:2]
    if len(sources) != 2 or not all(
        isinstance(source, torch.fx.Node) for source in sources
    ):
        return None
    left, right = sources
    assert isinstance(left, torch.fx.Node) and isinstance(right, torch.fx.Node)
    input_val = left.meta.get("val")
    right_val = right.meta.get("val")
    if (
        not isinstance(output_val, torch.Tensor)
        or not isinstance(input_val, torch.Tensor)
        or not isinstance(right_val, torch.Tensor)
        or right_val.shape != input_val.shape
        or output_val.ndim != input_val.ndim + 1
        or output_val.shape[-1] != 2
        or input_val.ndim == 0
    ):
        return None

    left_meta = _split_source_coord_meta(left)
    right_meta = _split_source_coord_meta(right)
    if (
        left_meta is None
        or left_meta != right_meta
        or len(left_meta) != output_val.ndim
    ):
        return None
    return left_meta


def _split_source_coord_meta(node: torch.fx.Node) -> list[object | None] | None:
    """Trace a pointwise join operand back to the split input it reconstructs.

    Returns that input's full coordinate list (its last entry is the minor
    pair coordinate the join selects with).
    """
    if node.op != "call_function":
        return None
    if node.target is operator.getitem and node.args:
        split_node = node.args[0]
        if (
            isinstance(split_node, torch.fx.Node)
            and split_node.target is hl_split
            and split_node.args
            and isinstance(split_node.args[0], torch.fx.Node)
        ):
            split_input_meta = split_node.args[0].meta.get(CUTE_DIM_LOCAL_COORD_META)
            if (
                isinstance(split_input_meta, (list, tuple))
                and split_input_meta
                and isinstance(split_input_meta[-1], dict)
            ):
                return split_result_layout([*split_input_meta])
        return None

    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor):
        return None
    from ..inductor_lowering import PointwiseLowering

    if not isinstance(node.meta.get("lowering"), PointwiseLowering):
        return None
    discovered: list[list[object | None]] = []
    for input_node in node.all_input_nodes:
        input_value = input_node.meta.get("val")
        if (
            not isinstance(input_value, torch.Tensor)
            or input_value.shape != value.shape
        ):
            continue
        meta = _split_source_coord_meta(input_node)
        if meta is not None and meta not in discovered:
            discovered.append(meta)
    return discovered[0] if len(discovered) == 1 else None


def _split_minor_coord_meta(node: torch.fx.Node) -> dict[object, object] | None:
    """Trace a pointwise join operand back to the split's minor coordinate."""
    meta = _split_source_coord_meta(node)
    if meta is None:
        return None
    minor = meta[-1]
    return dict(minor) if isinstance(minor, dict) else None


def view_coord_dims(node: torch.fx.Node) -> list[int]:
    """The dims of ``node`` that carry split-view coordinates."""
    meta = node.meta.get(CUTE_DIM_LOCAL_COORD_META)
    if not isinstance(meta, (list, tuple)):
        return []
    return [
        dim
        for dim, info in enumerate(meta)
        if isinstance(info, dict) and isinstance(info.get("block_id"), int)
    ]


# Ops that take a split-view operand without combining it with anything and
# carry its coordinates to their result (``annotate_view_subtiles``).
_VIEW_COORD_CARRIERS = frozenset({*_PASS_THROUGH_TARGETS, hl_subscript})

# A dim's lane coordinate ``(block, divisor, modulus)``, standing for
# ``(coord(block) // divisor) % modulus``; ``None`` when no lane owns the dim.
_Descriptor = tuple[int, int, int] | None
# A lane coordinate read beside others (``shared_lane_conflict``): a dim's
# descriptor, or a block's own lane, whose extent may be unknown.
LaneCoordinate = tuple[int, int, int | None]


class _Slot(NamedTuple):
    """A dim a load or store subscript addresses.

    ``kind`` is ``"unit"`` (``None``), ``"tile"``, ``"full"`` (``:``),
    ``"partial"`` (another slice) or ``"index"``, whose ``indexers`` are the
    tensor indexer dims meeting there.  A tile addresses the dim by its
    block's coordinate below its extent (a ``tile_with_offset`` sub-tile of
    the epilogue subtiling masks the rest), ``lane``.
    """

    kind: str
    indexers: tuple[tuple[torch.fx.Node, int], ...] = ()
    lane: _Descriptor = None


def check_view_coord_consumers(cg: CodegenInterface, node: torch.fx.Node) -> None:
    """Refuse an op that would read a split-view dim at another coordinate.

    A dim of a split view (``x[tile, :].view(tile, 2, half)`` feeding
    ``hl.split``), of the split's results and of what
    ``annotate_view_subtiles`` carries them to has no block of its own: every
    thread of the source block holds the element at the sub-coordinate
    ``(coord // divisor) % modulus`` of its lane (several threads the same
    one).  An op reads it right only when it addresses that dim by the same
    sub-coordinate: the views and casts carrying the metadata, ``hl.split``,
    an element-wise op, ``hl.join`` or ``torch.where`` whose operands all
    have that coordinate at the position (or broadcast there), a reshape
    that merges such dims back into a block's own coordinate, a store that
    re-addresses a full slice by it (``_apply_cute_value_coord_meta``; not
    beside a tensor index, where only a dim of one element, which every
    thread holds, is stored at each thread's own lane), and a gather whose
    index dim has it.  Anything else, such as a reduction, scan or matmul
    over it, a device loop that drops the metadata, or an operand distributed
    by another block's lane (``a * bias[tile, :]`` after a split of
    ``x[tile, :]``), would combine elements of different positions.
    """
    from ..inductor_lowering import PointwiseLowering

    operands = [operand for operand in node.all_input_nodes if view_coord_dims(operand)]
    if not operands or node.target in (hl_split, torch.ops.aten.sym_size.int):
        return
    if node.target in _VIEW_COORD_CARRIERS:
        # A carrier that could not map the dims has no metadata at all.  One
        # whose metadata holds no coordinate broadcast every view dim it was
        # given (``_unwidened``): its result is no view any more.
        conflict = (
            None
            if CUTE_DIM_LOCAL_COORD_META in node.meta
            else f"{operands[0].name} into a result without its coordinates"
        )
    elif node.target in (memory_ops.load, memory_ops.store):
        conflict = _memory_op_conflict(cg, node, operands)
    elif node.target in _VIEW_TARGETS:
        conflict = (
            None
            if CUTE_DIM_LOCAL_COORD_META in node.meta or _merges_view_coords(cg, node)
            else f"{operands[0].name} into dims whose lanes are not its coordinates"
        )
    elif node.target is torch.ops.aten.stack.default:
        # The stacked dim has no lane; only ``torch.unbind`` of it, which
        # ``hl.split`` resolves to the operands, reads the stack.
        conflict = _combination_conflict(cg, node)
        if conflict is None and not _only_unbound(node):
            conflict = f"{operands[0].name} into a stacked dim no lane owns"
    elif node.target in (hl_join, torch.ops.aten.where.self) or isinstance(
        node.meta.get("lowering"), PointwiseLowering
    ):
        conflict = _combination_conflict(cg, node)
    else:
        conflict = f"{operands[0].name} by block coordinates"
    if conflict is not None:
        raise exc.BackendUnsupported(
            "cute",
            f"{_target_name(node)} reads {conflict}, but dims "
            f"{view_coord_dims(operands[0])} of {operands[0].name} are hl.split "
            "view coordinates (a sub-coordinate of their source block's lane)",
        )
    # Every value with a split-view dim that an op takes or gives: none may
    # hold, in another dim, a coordinate of a block on the thread axis of
    # the view's source that the threads have too few pairs of.
    for value_node in (*operands, node):
        if (shared := _value_lane_conflict(cg, value_node)) is not None:
            raise exc.BackendUnsupported("cute", f"{_target_name(node)}: {shared}")


def _only_unbound(stack: torch.fx.Node) -> bool:
    """Whether every use of ``stack`` is an ``hl.split`` that unbinds it."""

    def unbinds(node: torch.fx.Node) -> bool:
        for user in node.users:
            if user.target is hl_split:
                source = user.args[0]
                assert isinstance(source, torch.fx.Node)
                if unbound_stack(source) is not stack:
                    return False
            elif not (
                user.target is torch.ops.aten.permute.default or is_noop_view(user)
            ) or not unbinds(user):
                return False
        return True

    return unbinds(stack)


def _target_name(node: torch.fx.Node) -> str:
    target = node.target
    if target is _mask_to:
        return "the operand masking of a reduction or matmul"
    if callable(target) and not isinstance(target, torch._ops.OpOverload):
        return target.__name__
    return str(target)


def _dim_descriptor(
    cg: CodegenInterface, node: torch.fx.Node, value: torch.Tensor, dim: int
) -> _Descriptor:
    """The lane coordinate distributing ``value``'s dim ``dim``.

    ``(block, divisor, modulus)`` as ``_subtile_coord_expr`` and
    ``_get_dim_local_coord`` address it: by the dim's split-view metadata, as
    ``coord // k`` for a ``block_size // k`` extent, or as the coordinate
    ``(block, 1, extent)`` of a block's own dim.  The modulus is clipped to
    what the block's extent leaves above the divisor, so equal coordinates
    compare equal.
    """
    env = CompileEnvironment.current()
    config = cg.device_function.config
    size = value.shape[dim]
    meta = node.meta.get(CUTE_DIM_LOCAL_COORD_META)
    info = meta[dim] if isinstance(meta, (list, tuple)) and dim < len(meta) else None
    divisor: object = 1
    modulus: object = None
    if isinstance(info, dict) and isinstance(info.get("block_id"), int):
        block_id = info["block_id"]
        # A tile split by ``tile.block_size // k`` records symbolic terms.
        divisor, modulus = (
            _resolve_tile_extent(term, env, config)
            if isinstance(term, torch.SymInt)
            else term
            for term in (info.get("divisor", 1), info.get("modulus"))
        )
    elif (block_id := env.get_block_id(size)) is None:
        expr = size.node._expr if isinstance(size, torch.SymInt) else None
        if isinstance(expr, FloorDiv) and isinstance(expr.args[1], sympy.Integer):
            block_id = env.get_block_id(expr.args[0])
            divisor = int(expr.args[1])
        else:
            block_id = _resolve_dim_block_id(cast("GenerateAST", cg), value, dim)
    if block_id is None:
        return None
    block_id = env.canonical_block_id(block_id)
    extent = env.block_sizes[block_id].from_config(config)
    if modulus is None and isinstance(extent, int) and isinstance(divisor, int):
        modulus = extent // divisor if extent % divisor == 0 else None
    if not (
        isinstance(extent, int)
        and isinstance(divisor, int)
        and isinstance(modulus, int)
    ):
        return None
    return block_id, divisor, min(modulus, -(-extent // divisor))


def _lane_strategy(cg: CodegenInterface, block_id: int) -> TileStrategy | None:
    """The strategy whose loop distributes ``block_id`` here, if one is open."""
    loops = cast("GenerateAST", cg).active_device_loops.get(block_id)
    return loops[-1].strategy if loops else None


def _thread_axis_owner(strategy: TileStrategy) -> TileStrategy:
    """The strategy whose thread axis ``strategy`` indexes: its own, or the
    sibling's it took instead of one (``plan_axis_partner``)."""
    partner = (
        strategy._cute_axis_partner
        if isinstance(strategy, PersistentReductionStrategy)
        else None
    )
    return strategy if partner is None else partner


def _coordinate_holders(
    extent: int, threads: int, width: int, divisor: int, modulus: int
) -> set[frozenset[int]]:
    """For each value of ``lane // divisor % modulus`` over a block of
    ``extent`` lanes, the threads of an axis of ``threads`` that have it
    among their lanes: the distinct sets of threads.  A thread walks the
    lanes ``(thread + threads * j) * width + v`` for ``v`` below ``width``
    (``emit_synthetic_lane_preamble``), and the threads and values repeat
    with ``lcm(threads * width, divisor * modulus)``."""
    holders: dict[int, set[int]] = {}
    for lane in range(min(extent, math.lcm(threads * width, divisor * modulus))):
        holders.setdefault(lane // divisor % modulus, set()).add(
            lane // width % threads
        )
    return {frozenset(held_by) for held_by in holders.values()}


def _axis_gives_every_pair(
    first: set[frozenset[int]], second: set[frozenset[int]]
) -> bool:
    """Whether some thread has each value of one coordinate together with
    each value of another: every set of ``first`` (``_coordinate_holders``)
    shares a thread with every set of ``second``."""
    return all(held_by & other for held_by in first for other in second)


def block_lane(cg: CodegenInterface, block_id: int) -> LaneCoordinate:
    """The coordinate of a block's own lane: ``(block, 1, extent)``, the
    extent ``None`` where the config gives no number for it."""
    block_id = CompileEnvironment.current().canonical_block_id(block_id)
    return block_id, 1, _block_extent(cg, block_id)


def _lanes_give_every_pair(
    extent: int, first: tuple[int, int], second: tuple[int, int]
) -> bool:
    """Whether the lanes of one block of ``extent`` have every pair of two
    of its coordinates, each a ``(divisor, modulus)``: a lane holds one
    value of each.  The dims of one split view do (``lane // 2 % 8`` with
    ``lane % 2``); the pairs and the halves of one row do not."""
    pairs = {
        (lane // first[0] % first[1], lane // second[0] % second[1])
        for lane in range(extent)
    }
    return len(pairs) == len({a for a, _ in pairs}) * len({b for _, b in pairs})


def _block_extent(cg: CodegenInterface, block_id: int) -> int | None:
    """The number of lanes of a block under the config, if it is one."""
    extent = (
        CompileEnvironment.current()
        .block_sizes[block_id]
        .from_config(cg.device_function.config)
    )
    return extent if isinstance(extent, int) else None


def _lane_holders(
    cg: CodegenInterface,
    strategy: TileStrategy,
    coordinate: LaneCoordinate,
    threads: int,
) -> set[frozenset[int]] | None:
    """``_coordinate_holders`` of a coordinate of ``strategy``'s block on an
    axis of ``threads``.  ``None`` where its lanes are not known: only a
    persistent block of a known extent has the layout that function
    models."""
    block, divisor, modulus = coordinate
    extent = _block_extent(cg, block)
    if (
        not isinstance(strategy, PersistentReductionStrategy)
        or extent is None
        or modulus is None
    ):
        return None
    return _coordinate_holders(
        extent, threads, strategy._cute_reduction_vec_width, divisor, modulus
    )


def shared_lane_conflict(
    cg: CodegenInterface,
    views: Sequence[LaneCoordinate],
    lanes: Sequence[LaneCoordinate],
) -> str | None:
    """Two coordinates that a value or a store reads together and that the
    lanes holding them give too few pairs of: the description of the
    conflict.

    ``views`` are the split-view coordinates read (``lane // divisor %
    modulus`` of their source blocks), ``lanes`` the other lane coordinates
    read beside them (``block_lane``).

    Two coordinates of one block are held by one lane, a pair at a time: the
    dims of one split view are every pair between them, the pairs and the
    halves of one row are not (``_lanes_give_every_pair``).

    Two blocks have every pair of their lanes where each has a thread axis
    or a lane loop of its own.  But a full-slice block may index a sibling's
    thread axis instead of claiming one (``plan_axis_partner``).  That is
    planned from the dims of the kernel's values and accesses, and a
    split-view dim is no dim of its source block: the plan does not see a
    value, or a store, that reads the source block's lane beside the lane
    of another block, or beside a view coordinate of another block.  Where
    the two blocks index one thread axis, a thread has only the pairs of
    the coordinates of its own lanes, and the remaining pairs are never
    computed or stored.  That is right only where the threads of the axis
    have every pair between them (``_axis_gives_every_pair``): beside a
    block's own lane, where every thread holds every value of the view's
    coordinate (the pairs of ``reshape([tile, 8, 2])`` on two threads of
    vector width 1, ``lane // 2``).
    """
    spec = CompileEnvironment.current().config_spec
    for position, view in enumerate(views):
        block, divisor, modulus = view
        first = _lane_strategy(cg, block)
        others = [(other, "view coordinate") for other in views[position + 1 :]]
        others += [(lane, "lane") for lane in lanes]
        for other, kind in others:
            if other[0] == block:
                extent = _block_extent(cg, block)
                if (
                    extent is not None
                    and modulus is not None
                    and other[2] is not None
                    and _lanes_give_every_pair(
                        extent, (divisor, modulus), (other[1], other[2])
                    )
                ):
                    continue
                return (
                    f"the hl.split view coordinate of block {block} (lane // "
                    f"{divisor} % {modulus}) meets the {kind} (lane // {other[1]} "
                    f"% {other[2]}) of the same block, and a lane of the block "
                    "has one pair of the two"
                )
            second = _lane_strategy(cg, other[0])
            if first is None or second is None or first is second:
                continue
            owner = _thread_axis_owner(first)
            if owner is not _thread_axis_owner(second) or not isinstance(
                owner, ReductionStrategy
            ):
                continue
            threads = owner._reduction_thread_count()
            if threads <= 1:
                continue
            holders = _lane_holders(cg, first, view, threads)
            other_holders = _lane_holders(cg, second, other, threads)
            if (
                holders is not None
                and other_holders is not None
                and _axis_gives_every_pair(holders, other_holders)
            ):
                continue
            # The block that took the axis is the one to move off it.
            moved = block if second is owner else other[0]
            counts = _config_entry("num_threads", spec.num_threads, block)
            widths = _config_entry("cute_vector_widths", spec.cute_vector_widths, block)
            covered = (
                ""
                if divisor == 1
                else f", or make {counts} * {widths} divide {divisor}"
            )
            return (
                f"the hl.split view coordinate of block {block} (lane // {divisor} "
                f"% {modulus}) meets the {kind} of block {other[0]} on one thread "
                f"axis of {threads} threads, where a thread has only the "
                f"coordinates of its own lanes: set "
                f"{_config_entry('num_threads', spec.num_threads, moved)} to a "
                f"count other than {threads}{covered}"
            )
    return None


def _config_entry(name: str, sequence: BlockIdSequence[Any], block_id: int) -> str:
    """How a config spells the entry of ``sequence`` for ``block_id``:
    ``num_threads[2]``."""
    if block_id not in sequence.valid_block_ids():
        return f"{name} of block {block_id}"
    return f"{name}[{sequence.block_id_to_index(block_id)}]"


def view_lane_conflict(
    cg: CodegenInterface,
    node: torch.fx.Node,
    value: torch.Tensor,
    view_dims: Iterable[int],
    lanes: Sequence[LaneCoordinate],
) -> str | None:
    """``shared_lane_conflict`` for the split-view dims ``view_dims`` of a
    value read beside ``lanes``."""
    views = [
        coordinate
        for dim in view_dims
        if (coordinate := _dim_descriptor(cg, node, value, dim)) is not None
    ]
    return shared_lane_conflict(cg, views, lanes)


def _value_lane_conflict(cg: CodegenInterface, node: torch.fx.Node) -> str | None:
    """A value whose split-view dim meets, in another of its dims, a lane or
    a view coordinate of a block on the same thread axis."""
    value = node.meta.get("val")
    view_dims = view_coord_dims(node)
    if not isinstance(value, torch.Tensor) or not view_dims:
        return None
    env = CompileEnvironment.current()
    lanes = [
        descriptor
        for dim in range(value.ndim)
        if dim not in view_dims
        and value.stride(dim) != 0
        and env.size_hint(value.shape[dim]) != 1
        and (descriptor := _dim_descriptor(cg, node, value, dim)) is not None
    ]
    conflict = view_lane_conflict(cg, node, value, view_dims, lanes)
    return None if conflict is None else f"the value {node.name}: {conflict}"


def _first_view_conflict(
    cg: CodegenInterface,
    entries: list[list[tuple[torch.fx.Node, torch.Tensor, int]]],
) -> str | None:
    """Describe the first position whose split-view dims meet another coordinate.

    ``entries`` lists, per position, the operand dims that meet there.
    """
    for position, dims in enumerate(entries):
        descriptors: dict[_Descriptor, str] = {}
        has_view = False
        for operand, value, dim in dims:
            if (
                value.stride(dim) == 0
                or CompileEnvironment.current().size_hint(value.shape[dim]) == 1
            ):
                continue
            has_view = has_view or dim in view_coord_dims(operand)
            descriptors.setdefault(
                _dim_descriptor(cg, operand, value, dim), f"{operand.name} dim {dim}"
            )
        if has_view and len(descriptors) > 1:
            return f"{' and '.join(descriptors.values())} at position {position} with different lane coordinates"
    return None


def _combination_conflict(cg: CodegenInterface, node: torch.fx.Node) -> str | None:
    """Operands of an element-wise combination whose split-view dims misalign.

    Operands meet as ``rebound_block_dims`` aligns them (a lower-rank
    operand's split-view dim is a non-tile dim, matched by extent); the
    result must keep the coordinates of every position a split-view dim
    reaches (``_pointwise_coord_meta`` takes them from same-rank operands).
    """
    consumer = rebound_consumer_dims(node)
    if consumer is None:
        return "split-view operands it cannot align"
    sizes, pointwise_placement = consumer
    env = CompileEnvironment.current()
    block_ids = tensor_dim_block_ids(env, sizes)
    entries: list[list[tuple[torch.fx.Node, torch.Tensor, int]]] = [[] for _ in sizes]
    view_positions: set[int] = set()
    for operand in rebound_operands(node):
        value = operand.meta.get("val")
        if not isinstance(value, torch.Tensor):
            continue
        positions = operand_positions(
            env, value, sizes, block_ids, pointwise_placement=pointwise_placement
        )
        for dim, position in enumerate(positions):
            if position >= 0:
                entries[position].append((operand, value, dim))
        # A view dim that the op broadcasts leaves the result no coordinate
        # to keep (``_unwidened``).
        view_positions.update(
            positions[dim]
            for dim in view_coord_dims(operand)
            if positions[dim] < 0
            or not _widened(value.shape[dim], sizes[positions[dim]])
        )
    if (conflict := _first_view_conflict(cg, entries)) is not None:
        return conflict
    if node.target is torch.ops.aten.stack.default:
        # The operands meet the result without its stacked dim.
        stacked = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
        assert isinstance(stacked, int)
        stacked %= len(sizes) + 1
        view_positions = {
            position + (position >= stacked) for position in view_positions
        }
    if not view_positions <= set(view_coord_dims(node)):
        return "split-view operands into a result without their coordinates"
    return None


def _subscript_slots(
    cg: CodegenInterface, subscript: Sequence[object]
) -> list[_Slot] | None:
    """The dims a load or store subscript addresses, one ``_Slot`` per dim.

    Several tensor indexers meet in one dim when they broadcast together,
    placed at the first one as ``_subscript_slot_dims`` places them.  ``None``
    for an entry the walk does not know.
    """
    env = CompileEnvironment.current()

    def fake(entry: object) -> object:
        if isinstance(entry, torch.fx.Node):
            return entry.meta.get("val")
        return entry

    indexers = [
        entry
        for entry in subscript
        if isinstance(entry, torch.fx.Node)
        and isinstance(entry.meta.get("val"), torch.Tensor)
    ]
    group = env.tensor_indexer_broadcast_group([fake(entry) for entry in subscript])
    slots: list[_Slot] = []
    for position, entry in enumerate(subscript):
        value = fake(entry)
        if entry is None:
            slots.append(_Slot("unit"))
        elif isinstance(value, torch.Tensor):
            assert isinstance(entry, torch.fx.Node)
            if group is None:
                for dim in env.tensor_indexer_dim_sources(value):
                    if dim is None:
                        if any(env.size_hint(size) != 1 for size in value.shape):
                            # Several input dims collapsed into one block: it
                            # has no single lane coordinate to compare.
                            return None
                        slots.append(_Slot("index"))
                    else:
                        slots.append(_Slot("index", ((entry, dim),)))
            elif position == group[0]:
                slots.extend(
                    _Slot("index", tuple((indexers[i], dim) for i, dim in sources))
                    for sources in env.tensor_indexer_broadcast_sources(group[1])
                )
        elif isinstance(value, torch.SymInt):
            offset_info = (
                entry.meta.get("tile_with_offset")
                if isinstance(entry, torch.fx.Node)
                else None
            )
            # A scalar index, of a block or not, addresses no dim of the
            # value (``block_scalar_origin``).
            block_id = (
                offset_info["block_id"]
                if offset_info is not None
                else env.get_block_id(value)
                if is_block_size_index(value)
                else None
            )
            if block_id is not None:
                slots.append(_Slot("tile", lane=_tile_lane(cg, block_id, offset_info)))
        elif isinstance(entry, slice):
            slots.append(_Slot("full" if entry == slice(None) else "partial"))
        elif not isinstance(entry, int):
            return None
    return slots


def _tile_lane(
    cg: CodegenInterface, block_id: int, offset_info: dict[str, object] | None
) -> _Descriptor:
    """The lane coordinate a tile subscript entry addresses its dim by."""
    env = CompileEnvironment.current()
    config = cg.device_function.config
    block_id = env.canonical_block_id(block_id)
    extent = env.block_sizes[block_id].from_config(config)
    size = None if offset_info is None else offset_info.get("block_size")
    limit = (
        extent
        if size is None
        else _resolve_tile_extent(cast("int | torch.SymInt", size), env, config)
    )
    if not isinstance(extent, int) or not isinstance(limit, int):
        return None
    return block_id, 1, min(limit, extent)


def _memory_op_conflict(
    cg: CodegenInterface, node: torch.fx.Node, operands: list[torch.fx.Node]
) -> str | None:
    """A load or store addressing a split-view operand at another coordinate.

    A tensor indexer and an ``extra_mask`` are read per thread like
    element-wise operands (the mask right-aligned to the accessed dims, as
    ``tl.load`` / ``tl.store`` AND it), so their dims must have the
    coordinate of the element the thread accesses there: the loaded value's
    own (a ``block_size // k`` extent), or the stored value's.  A stored
    value's split-view dim must otherwise land on a full slice, which
    ``_apply_cute_value_coord_meta`` re-addresses by the value's coordinate,
    or on a tile of the same coordinate.  The re-addressing exists only for
    a store into a tensor through a subscript without a tensor index: beside
    one, and in a store into a stack tensor (which takes its address from
    ``StackTensorAddress``), a view dim on a full slice is refused unless
    its coordinate does not vary.  A store's mask is read at its own
    coordinate, so a split-view dim of the mask needs the position to be
    addressed by that coordinate: a full slice that the value re-addresses
    by it, or a tile that has it.
    """
    subscript = node.args[1]
    if node.target is memory_ops.store:
        value_node = node.args[2]
        mask = node.args[3] if len(node.args) > 3 else None
    else:
        value_node = node
        mask = node.args[2] if len(node.args) > 2 else None
    slots = (
        _subscript_slots(cg, subscript)
        if isinstance(subscript, (list, tuple))
        else None
    )
    indexers = {indexer for slot in slots or () for indexer, _ in slot.indexers}
    for operand in operands:
        if (
            operand not in indexers
            and operand is not value_node
            and operand is not mask
        ):
            return f"{operand.name} outside its subscript, value and mask"
    value = (
        value_node.meta.get("val") if isinstance(value_node, torch.fx.Node) else None
    )
    if slots is None or not isinstance(value, torch.Tensor):
        return f"{operands[0].name} through a subscript the check cannot walk"
    assert isinstance(value_node, torch.fx.Node)
    entries: list[list[tuple[torch.fx.Node, torch.Tensor, int]]] = [[] for _ in slots]
    aligned: list[tuple[torch.fx.Node, torch.Tensor]] = [(value_node, value)]
    if isinstance(mask, torch.fx.Node) and isinstance(
        mask_value := mask.meta.get("val"), torch.Tensor
    ):
        aligned.append((mask, mask_value))
    for operand, operand_value in aligned:
        offset = len(slots) - operand_value.ndim
        if offset < 0:
            return f"{operand.name} at a higher rank than its subscript"
        for dim in range(operand_value.ndim):
            entries[offset + dim].append((operand, operand_value, dim))
    offset = len(slots) - value.ndim
    # The store's re-addressing maps the value's dims to the subscript's
    # entries with ``_cute_load_output_dims``, which has no mapping for a
    # subscript with a tensor index (one of no dims included).
    assert isinstance(subscript, (list, tuple))
    tensor_index = node.target is memory_ops.store and any(
        isinstance(entry, torch.fx.Node)
        and isinstance(entry.meta.get("val"), torch.Tensor)
        for entry in subscript
    )
    # Nor is a store into a stack tensor re-addressed: its lowering builds
    # the address with ``StackTensorAddress`` and returns.
    stack_target = node.target is memory_ops.store and isinstance(node.args[0], tuple)
    # The coordinate each position of a store is addressed by, where a split
    # view decides it: the stored value's on a full slice.
    addressed: dict[int, _Descriptor] = {}
    for dim in view_coord_dims(value_node):
        slot = slots[offset + dim]
        coordinate = _dim_descriptor(cg, value_node, value, dim)
        if (
            slot.kind == "full"
            and (tensor_index or stack_target)
            and (coordinate is None or coordinate[2] != 1)
        ):
            # Not re-addressed, every thread would store its element at its
            # own lane of the slice.  A coordinate that does not vary (a view
            # dim of one element) names the element every thread holds,
            # whatever its lane.  A dim that a broadcast widened has no
            # coordinate (``_unwidened``) and is not among these dims.
            where = "beside a tensor index" if tensor_index else "into a stack tensor"
            return (
                f"{value_node.name} dim {dim} through ':' {where} "
                "(only a store into a tensor through tiles, ints, None and ':' "
                "addresses the ':' by the view's coordinate)"
            )
        # A full slice is re-addressed by the value's coordinate; a tile only
        # addresses the coordinate it has.
        if slot.kind not in ("index", "full") and (
            slot.lane is None or slot.lane != coordinate
        ):
            kind = "slice" if slot.kind == "partial" else slot.kind
            return f"{value_node.name} dim {dim} through a {kind} other than ':'"
        if slot.kind == "full" and coordinate is not None and coordinate[2] != 1:
            addressed[offset + dim] = coordinate
    if node.target is memory_ops.store and len(aligned) > 1:
        # The mask is evaluated at its own coordinate.  Where the stored value
        # has none (it broadcasts over the ':', or has fewer dims), the ':' is
        # addressed by its own lane and a tile by its own, so a split-view dim
        # of the mask has to be that coordinate.
        mask_node, mask_value = aligned[1]
        mask_offset = len(slots) - mask_value.ndim
        for dim in view_coord_dims(mask_node):
            coordinate = _dim_descriptor(cg, mask_node, mask_value, dim)
            if coordinate is not None and coordinate[2] == 1:
                continue
            slot = slots[mask_offset + dim]
            if slot.kind == "index":
                continue
            address = (
                addressed.get(mask_offset + dim) if slot.kind == "full" else slot.lane
            )
            if address is None or address != coordinate:
                kind = "':'" if slot.kind == "full" else f"a {slot.kind}"
                return (
                    f"the mask {mask_node.name} dim {dim} over {kind} that the "
                    "store addresses by another coordinate (a ':' is addressed by "
                    "the stored value's hl.split view coordinate, and by its own "
                    "lane where the value has none)"
                )
    for position, slot in enumerate(slots):
        for indexer, dim in slot.indexers:
            entries[position].append((indexer, indexer.meta["val"], dim))
    return _first_view_conflict(cg, entries)


def _merges_view_coords(cg: CodegenInterface, node: torch.fx.Node) -> bool:
    """Whether a reshape of a split view lands each element on its own lane.

    Groups the non-unit dims of the input and the output into runs of equal
    element counts and requires each input run, composed digit by digit
    (``(b, d * m, m')`` above ``(b, d, m)`` is ``(b, d, m * m')``), to be
    the coordinate the output run's dims own: the hl.join, permute, reshape
    that rebuilds the tile a split view split.
    """
    source = node.args[0]
    value = node.meta.get("val")
    if not isinstance(source, torch.fx.Node) or not isinstance(value, torch.Tensor):
        return False
    source_value = source.meta.get("val")
    if not isinstance(source_value, torch.Tensor):
        return False
    env = CompileEnvironment.current()
    config = cg.device_function.config

    def digits(
        owner: torch.fx.Node, tensor: torch.Tensor
    ) -> list[tuple[int, _Descriptor]] | None:
        result = []
        for dim, size in enumerate(tensor.shape):
            extent = _resolve_tile_extent(size, env, config)
            if extent is None:
                return None
            if extent != 1:
                result.append((extent, _dim_descriptor(cg, owner, tensor, dim)))
        return result

    def compose(run: list[tuple[int, _Descriptor]]) -> _Descriptor:
        composed = run[-1][1]
        for _, descriptor in reversed(run[:-1]):
            if composed is None or descriptor is None:
                return None
            block_id, divisor, modulus = descriptor
            if block_id != composed[0] or divisor != composed[1] * composed[2]:
                return None
            composed = (block_id, composed[1], modulus * composed[2])
        return composed

    inputs = digits(source, source_value)
    outputs = digits(node, value)
    if inputs is None or outputs is None:
        return False
    while inputs or outputs:
        if not inputs or not outputs:
            return False
        input_run = [inputs.pop(0)]
        output_run = [outputs.pop(0)]
        input_count = input_run[0][0]
        output_count = output_run[0][0]
        while input_count != output_count:
            if input_count < output_count and inputs:
                input_run.append(inputs.pop(0))
                input_count *= input_run[-1][0]
            elif output_count < input_count and outputs:
                output_run.append(outputs.pop(0))
                output_count *= output_run[-1][0]
            else:
                return False
        composed = compose(input_run)
        if composed is None or composed != compose(output_run):
            return False
    return True
