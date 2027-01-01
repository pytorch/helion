"""Free ``hl.arange`` (iota) analysis: which arange dims are lanes, indices or free.

A free ``hl.arange`` that indexes loads / stores may need a synthetic
thread axis of its own. ``cute_free_arange_lanes`` builds the kernel's
``FreeArangeLanes`` (the positional lane classes of the arange dims of every
value) once per device function, and the memory emitters
(``memory_ops``, ``emitters/memory_access``) and ``aten_lowering`` read it.
The graph is read only. Chosen coordinates are recorded in the codegen state.
"""

from __future__ import annotations

import math
import operator
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch
from torch.fx.node import Node

from ... import exc
from ..._utils import next_power_of_2
from ...language import _tracing_ops
from ...language import creation_ops
from ...language import memory_ops
from ...language import view_ops
from ...language.atomic_ops import ATOMIC_OPS
from ...language.atomic_ops import atomic_extra_mask
from ...language.reduce_ops import _reduce
from ...language.scan_ops import _associative_scan
from ..compile_environment import CompileEnvironment
from ..compile_environment import _symint_expr
from ..indexing_strategy import LANE_PRESERVING_OPS
from ..indexing_strategy import SubscriptIndexing
from ..indexing_strategy import index_axes
from ..indexing_strategy import load_index_axes
from ..indexing_strategy import subscript_value_dims
from ..rebound_dims import VIEW_TARGETS
from ..utils import compute_slice_size
from .state import cute_codegen_state

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from ..generate_ast import GenerateAST

    _Slot = tuple[Node, int]


def _view_axes(
    node: Node, source_value: torch.Tensor, value: torch.Tensor
) -> list[tuple[int, int]] | None:
    """Map preserved axes from the source tensor to a view."""
    target = node.target
    pairs: list[tuple[int, int]] = []
    if target is view_ops.subscript:
        entries = node.args[1]
        if not isinstance(entries, (list, tuple)):
            return None
        source_dim = output_dim = 0
        for entry in entries:
            if entry is None:
                output_dim += 1
            elif isinstance(entry, slice) and entry == slice(None):
                pairs.append((source_dim, output_dim))
                source_dim += 1
                output_dim += 1
            else:
                return None
        pairs.extend(
            (source_dim + i, output_dim + i)
            for i in range(source_value.ndim - source_dim)
        )
    elif target is torch.ops.aten.permute.default:
        dims = node.args[1]
        assert isinstance(dims, (list, tuple))
        pairs = []
        for output_dim, dim in enumerate(dims):
            assert isinstance(dim, int)
            pairs.append((dim % source_value.ndim, output_dim))
    elif target is torch.ops.aten.unsqueeze.default:
        new_dim = node.args[1]
        assert isinstance(new_dim, int)
        new_dim %= value.ndim
        pairs = [
            (source_dim, source_dim + (source_dim >= new_dim))
            for source_dim in range(source_value.ndim)
        ]
    elif target is torch.ops.aten.expand.default:
        offset = value.ndim - source_value.ndim
        pairs = [
            (source_dim, source_dim + offset) for source_dim in range(source_value.ndim)
        ]
    elif target in (torch.ops.aten.slice.Tensor, torch.ops.aten.select.int):
        from .static_indexing import shape_only_indices
        from .static_indexing import static_tensor_index

        # The scalar lowering passes full slices and singleton selects
        # through unchanged. Keep the same coordinates on both sides.
        index = static_tensor_index(node)
        if index is None or not shape_only_indices(*index):
            return None
        for dim, entry in enumerate(index[1]):
            if isinstance(entry, slice):
                pairs.append((dim, len(pairs)))
    else:
        return None
    return pairs


_SORTS = (torch.ops.aten.sort.default, torch.ops.aten.sort.stable)


def _is_pointwise_part(value: Node, user: Node) -> bool:
    """Whether ``user`` is a pointwise buffer of a lowering that made
    several (``_inductor_lowering_extra``: a mean divides the sum of its
    extra node, a variance squares deviations on one), reading ``value``
    element for element."""
    from ..inductor_lowering import PointwiseLowering

    extra = _tracing_ops._inductor_lowering_extra
    return isinstance(user.meta.get("lowering"), PointwiseLowering) and (
        user.target is extra or value.target is extra
    )


def _range_axes(value: Node, dim: int, user: Node, out: object = None) -> Iterator[int]:
    """The axes of user that carry the given range dimension of value;
    ``out`` is one result of a user that returns several."""
    src = value.meta.get("val")
    if out is None:
        out = user.meta.get("val")
    if not isinstance(src, torch.Tensor) or not isinstance(out, torch.Tensor):
        return
    # A pointwise operand or a load mask broadcasts from the right.
    aligned = out.ndim - src.ndim + dim
    if user.target is memory_ops.load:
        if value is user.args[2]:
            yield aligned
        indices = user.args[1]
        axes = load_index_axes(user)
        if axes is not None and isinstance(indices, (list, tuple)):
            for pos, idx in enumerate(indices):
                if idx is value and pos in axes and dim < len(axes[pos]):
                    axis = axes[pos][dim]
                    if axis is not None:
                        yield axis
    elif (
        user.target in (_tracing_ops._phi, _tracing_ops._mask_to)
        or user.target in _LANE_PASSTHROUGH_TARGETS
        or _is_elementwise(user.target)
        or _is_pointwise_part(value, user)
    ):
        yield aligned
    elif user.target is _associative_scan or user.target in _SORTS:
        # The results of a scan and of a sort have the shapes of the inputs.
        yield dim
    elif user.target in VIEW_TARGETS or user.target in (
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.default,
    ):
        # A reshape preserves a dimension if both its size and the
        # number of elements to its right stay the same.
        env = CompileEnvironment.current()
        for i, size in enumerate(out.shape):
            if env.known_equal(size, src.size(dim)) and env.known_equal(
                math.prod(out.shape[i + 1 :]), math.prod(src.shape[dim + 1 :])
            ):
                yield i
    else:
        for old, new in _view_axes(user, src, out) or ():
            if old == dim:
                yield new


ATOMIC_RANGE_COPIES = frozenset(
    {
        _tracing_ops._new_var,
        torch.ops.aten.clone.default,
        torch.ops.aten.detach.default,
        torch.ops.prims.convert_element_type.default,
    }
)


def _literal_bounds(
    length: object, start: object, step: object
) -> tuple[int, int] | None:
    """The least and the greatest index of a range, where both are literal."""
    if not (
        isinstance(length, int) and isinstance(start, int) and isinstance(step, int)
    ):
        return None
    first, last = sorted((start, start + step * (length - 1)))
    return first, last


def range_passes_int32(length: object, start: object, step: object) -> bool:
    """Whether an index of the range is past Int32, the type of the backend's
    coordinates. A range without literal bounds is taken to stay in Int32."""
    bounds = _literal_bounds(length, start, step)
    limits = torch.iinfo(torch.int32)
    return bounds is not None and not (
        limits.min <= bounds[0] and bounds[1] <= limits.max
    )


def range_is_exact_in(source: Node, dtype: torch.dtype) -> bool:
    """Whether Int32 and ``dtype`` both hold every index of ``source``.

    An atomic's loop counts over the range itself in Int32 and would lose a
    cast that wraps or rounds an index.
    """
    length = source.args[0]
    start = source.kwargs.get("start", 0)
    step = source.kwargs.get("step", 1)
    if range_passes_int32(length, start, step):
        return False
    if (bounds := _literal_bounds(length, start, step)) is None:
        return dtype in (torch.int32, torch.int64)
    first, last = bounds
    if dtype is torch.bool:
        return first >= 0 and last <= 1
    if dtype.is_floating_point or dtype.is_complex:
        # The integers up to this magnitude have no gaps.
        limit = 2 / torch.finfo(dtype).eps
        return -limit <= first and last <= limit
    limits = torch.iinfo(dtype)
    return limits.min <= first and last <= limits.max


def _branch_results(cg: GenerateAST, call: Node, value: Node) -> Iterator[Node]:
    """Results assigned in either arm or passed through from the outer scope."""
    from ..device_ir import IfGraphInfo

    true_id = call.args[1]
    if not isinstance(true_id, int):
        return
    info = cg.get_graph(true_id)
    if not isinstance(info, IfGraphInfo) or not info.branches_outputs:
        return
    taken = cg.device_function.constexpr_taken_graph_id(call)
    for use in call.users:
        if use.target is not operator.getitem or not isinstance(use.args[1], int):
            continue
        # (the results of the if side, then those of the else side)
        side = use.args[1] // len(info.branches_outputs)
        if taken is not None and call.args[1 + side] != taken:
            continue
        source = info.result_source(call, use.args[1])
        if source is value:
            yield use
        elif isinstance(source, tuple):
            graph_id, slot = source
            branch = cg.get_graph(graph_id).graph
            items = branch.find_nodes(op="output")[0].args[0]
            if isinstance(items, (list, tuple)) and items[slot] is value:
                yield use


def _captured_range_users(cg: GenerateAST, call: Node, value: Node) -> Iterator[Node]:
    """Uses of a captured value across a for loop or conditional, without
    the side of a conditional that the config's code leaves out
    (``DeviceFunction.constexpr_taken_graph_id``)."""
    children: tuple[tuple[int, int], ...]
    if call.target is _tracing_ops._if:
        yield from _branch_results(cg, call, value)
        taken = cg.device_function.constexpr_taken_graph_id(call)
        children = tuple(
            (key, position)
            for key, position in ((1, 3), (2, 4))
            if taken is None or call.args[key] == taken
        )
    elif _tracing_ops.is_for_loop_target(call.target):
        children = ((0, 3),)
    else:
        return
    for key, position in children:
        graph_id, args = call.args[key], call.args[position]
        if isinstance(graph_id, int) and isinstance(args, (tuple, list)):
            inputs = cg.get_graph(graph_id).graph.find_nodes(op="placeholder")
            for arg, param in zip(args, inputs, strict=False):
                if arg is value:
                    yield param


def _range_uses(
    cg: GenerateAST, source: Node, length: int, unfollowed: list[Node] | None = None
) -> Iterator[tuple[Node, int, Node]]:
    """Each ``(value, dim, user)`` where a user reads the range's axis.

    A loop can compute a whole vector before the reduction sweep. Follow
    its capture and result slots, including both arms of a branch that the
    config's code holds. A scalar subscript adds no axis, and a mask can
    carry the same lanes as an index.

    The walk fails open: an operation that ``_range_axes`` has no rule for
    ends it, and what reads the range's axis behind that operation is not
    seen. ``unfollowed`` collects the users at which it ends with a tensor
    that something reads (an atomic's previous values among them) and the
    while loops, which are not entered, for a caller that fails closed
    (``cute_range_tile``, in a kernel that folds a custom combine).
    """
    from ..device_ir import WhileLoopGraphInfo
    from ..device_ir import control_flow_parent_entries

    graphs = cg.codegen_graphs
    by_graph = {g.graph: g for g in graphs}
    parents = control_flow_parent_entries(graphs)

    def returned(value: Node, output: Node) -> Iterator[Node]:
        parent = parents.get(by_graph[value.graph].graph_id)
        items = output.args[0]
        if parent is None or not isinstance(items, (tuple, list)):
            return
        call, _ = parent
        if call.target is _tracing_ops._if:
            yield from _branch_results(cg, call, value)
        elif _tracing_ops.is_for_loop_target(call.target):
            for use in call.users:
                if (
                    use.target is operator.getitem
                    and isinstance(use.args[1], int)
                    and items[use.args[1]] is value
                ):
                    yield use

    seen: set[_Slot] = set()
    pending = [(source, 0)]
    while pending:
        value, dim = pending.pop()
        if (value, dim) in seen:
            continue
        seen.add((value, dim))
        for user in value.users:
            if user.op == "output":
                pending.extend((use, dim) for use in returned(value, user))
                if unfollowed is not None and isinstance(
                    by_graph[value.graph], WhileLoopGraphInfo
                ):
                    # A value that the body of a while loop returns: the
                    # parents above hold no while loop.
                    unfollowed.append(user)
                continue
            if (
                _tracing_ops.is_for_loop_target(user.target)
                or user.target is _tracing_ops._if
            ):
                pending.extend(
                    (use, dim) for use in _captured_range_users(cg, user, value)
                )
                continue
            yield value, dim, user
            if _reduced_block(value, dim, user) is not None:
                continue
            # An operation of several results (a tuple ``hl.reduce`` or scan,
            # ``var_mean``) hands them on by ``getitem``.
            results = (
                [user]
                if isinstance(user.meta.get("val"), torch.Tensor)
                else [use for use in user.users if use.target is operator.getitem]
            )
            if (axis := _axis_behind_reduction(value, dim, user)) is not None:
                pending.extend((result, axis) for result in results)
                continue
            followed = False
            for result in results:
                out = result.meta.get("val")
                if not isinstance(out, torch.Tensor):
                    continue
                for axis in _range_axes(value, dim, user, out):
                    if 0 <= axis < out.ndim and _has_length(out.size(axis), length):
                        pending.append((result, axis))
                        followed = True
            if (
                not followed
                and unfollowed is not None
                # A result that nothing reads, or that is no tensor, such as
                # a size, hands no axis on.  A while loop is not entered.
                and (
                    user.target is _tracing_ops._while_loop
                    or any(
                        isinstance(result.meta.get("val"), torch.Tensor)
                        and result.users
                        for result in results
                    )
                )
            ):
                unfollowed.append(user)


def _reduced_block(value: Node, dim: int, user: Node) -> int | None:
    """The block of the reduction that ``user`` runs over ``dim``, if any."""
    from ..inductor_lowering import ReductionLowering

    lowering = user.meta.get("lowering")
    tensor = value.meta.get("val")
    if (
        isinstance(lowering, ReductionLowering)
        and isinstance(tensor, torch.Tensor)
        # (the user's operation: a mean sums on an extra node)
        and dim in lowering._get_reduction_dims(user.meta["orig_node"], tensor)
    ):
        return lowering.block_index
    if user.target is _reduce and isinstance(tensor, torch.Tensor):
        # An ``hl.reduce`` that stays an API op (a combine function of the
        # user's own, an arg-reduction) has no ``ReductionLowering``.  Its
        # dim's block is the one its lowering reduces
        # (``reduce_ops._dim_reduction_strategy``).
        reduced = user.args[2] if len(user.args) > 2 else user.kwargs.get("dim")
        if reduced is None or cast("int", reduced) % tensor.ndim == dim:
            return CompileEnvironment.current().resolve_block_id(tensor.shape[dim])
    return None


def _has_length(size: int | torch.SymInt, length: int) -> bool:
    """Whether a dim of ``size`` holds the range's ``length`` elements: the
    sizes are equal, or ``size`` is the symbol of the reduction block that a
    dim of that length resolves to (a row gathered by the range beside a
    reduction of the same extent)."""
    env = CompileEnvironment.current()
    if env.known_equal(size, length):
        return True
    block_id = env.get_block_id(size)
    return (
        block_id is not None
        and env.block_sizes[block_id].reduction
        and env.resolve_block_id(length) == block_id
    )


def _axis_behind_reduction(value: Node, dim: int, user: Node) -> int | None:
    """The axis that ``dim`` of ``value`` has in the results of ``user``, a
    reduction over other dims; None for any other ``user``."""
    from ..inductor_lowering import ReductionLowering

    lowering = user.meta.get("lowering")
    tensor = value.meta.get("val")
    if not isinstance(tensor, torch.Tensor):
        return None
    if isinstance(lowering, ReductionLowering):
        reduced = lowering._get_reduction_dims(user.meta["orig_node"], tensor)
        out = user.meta.get("val")
        kept = isinstance(out, torch.Tensor) and out.ndim == tensor.ndim
    elif user.target is _reduce and len(user.args) > 3 and user.args[2] is not None:
        reduced = [cast("int", user.args[2]) % tensor.ndim]
        kept = bool(user.args[3])
    else:
        return None
    if dim in reduced:
        return None
    return dim if kept else dim - sum(r < dim for r in reduced)


def cute_range_reaches_rolled_reduction(
    cg: GenerateAST, source: Node, block_id: int, length: int
) -> bool:
    """Does this range feed the rolled axis, rather than a same-sized row?"""
    from ..device_ir import ReductionLoopGraphInfo

    rolled = {
        info.graph
        for info in cg.codegen_graphs
        if isinstance(info, ReductionLoopGraphInfo)
    }
    return any(
        user.graph in rolled and _reduced_block(value, dim, user) == block_id
        for value, dim, user in _range_uses(cg, source, length)
    )


def cute_range_tile(cg: GenerateAST, source: Node, length: int) -> int | None:
    """The tile that this range runs along, element by element, in an access.

    A trace does not hold the literal length of a mask or of a stored value
    against the tile's block size, so a range matched by its length alone can
    take a reduction of the same length for the tile. ``None`` where the
    range meets no tile.
    """
    env = CompileEnvironment.current()
    blocks: set[int | None] = set()
    unfollowed: list[Node] = []
    for value, dim, user in _range_uses(cg, source, length, unfollowed):
        if (reduced := _reduced_block(value, dim, user)) is not None:
            blocks.add(reduced)
        else:
            blocks.update(_accessed_blocks(value, dim, user))
    if unfollowed and _folds_custom_combine(cg):
        # A reduction of the range's axis, or an access of a tile, behind an
        # operation that the walk does not follow would not be seen.  A
        # kernel that folds a custom combine compiles only since that fold,
        # so none that worked is refused here.
        end = unfollowed[0]
        loop = end.op == "output" or end.target is _tracing_ops._while_loop
        raise exc.BackendUnsupported(
            "cute",
            "one hl.arange() through "
            f"{'a while loop' if loop else getattr(end.target, '__name__', end.target)}, "
            "where its axis is not followed, "
            "in a kernel that folds a custom hl.reduce combine",
        )
    tiles = {b for b in blocks if b is not None and not env.block_sizes[b].reduction}
    if not tiles:
        return None
    if len(blocks) > 1:
        raise exc.BackendUnsupported(
            "cute", "one hl.arange() along a tile and along another dimension"
        )
    return tiles.pop()


def _folds_custom_combine(cg: GenerateAST) -> bool:
    """Whether the config's code folds an ``hl.reduce`` under a combine
    function of the user's own (``reduce_ops.has_custom_combine``)."""
    from .reduce_ops import has_custom_combine

    live = CompileEnvironment.current().backend.constexpr_live_graph_ids(
        cg.device_function
    )
    return any(
        node.target is _reduce
        and has_custom_combine(node, cg.get_graph(cast("int", node.args[0])))
        for info in cg.codegen_graphs
        if live is None or info.graph_id in live
        for node in info.graph.nodes
    )


def _accessed_blocks(value: Node, dim: int, user: Node) -> Iterator[int | None]:
    """The block of each dim that ``value``'s ``dim`` meets in a load's mask or
    in the index, the value or the mask of a store or an atomic (None: a dim
    that no block sizes)."""
    env = CompileEnvironment.current()
    region: Sequence[int | torch.SymInt]
    operands: Sequence[object]
    if user.target is memory_ops.load:
        operands, region = user.args[2:3], user.meta["val"].shape
    elif (user.target is memory_ops.store or user.target in ATOMIC_OPS) and isinstance(
        user.args[0], Node
    ):
        if user.target is memory_ops.store:
            operands = user.args[2:4]
        else:
            # (target, index, *values, sem, extra_mask), as
            # ``_prepare_mem_args`` lays an atomic's arguments out.
            operands = (*user.args[2:-2], atomic_extra_mask(user.args))
        entries = cast("list[object]", user.args[1])
        # A tensor index sizes its dims of the stored region itself.
        if any(entry is value for entry in entries):
            yield None
        index = torch.fx.map_arg(user.args[1], lambda arg: arg.meta["val"])
        region = SubscriptIndexing.compute_shape(
            user.args[0].meta["val"], cast("list[object]", index)
        )
    else:
        return
    if value in operands:
        axis = len(region) - value.meta["val"].ndim + dim
        yield None if axis < 0 else env.get_block_id(region[axis])


def _is_atomic_tensor_index_iota_user(source_node: Node, user: Node) -> bool:
    if user.op != "call_function" or not callable(user.target):
        return False
    target_name = getattr(user.target, "__name__", "")
    if not target_name.startswith("atomic_") or len(user.args) < 2:
        return False
    index_arg = user.args[1]
    return (
        isinstance(index_arg, (list, tuple))
        and len(index_arg) == 1
        and index_arg[0] is source_node
        and all(arg is not source_node for arg in user.args[2:])
    )


def cute_iota_has_atomic_tensor_index_only_users(
    source_node: Node, cg: GenerateAST
) -> bool:
    """The atomics enumerate the bare range themselves, even across captures."""
    seen: set[Node] = set()
    pending = [source_node]
    found = False
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        if not range_is_exact_in(source_node, value.meta["val"].dtype):
            return False
        for user in value.users:
            if _is_atomic_tensor_index_iota_user(value, user):
                found = True
            elif user.target in ATOMIC_RANGE_COPIES:
                pending.append(user)
            elif captures := list(_captured_range_users(cg, user, value)):
                pending.extend(captures)
            else:
                return False
    return found


# Per-thread pointwise / reshape ops that keep each thread's scalar element in
# place. A free ``hl.arange`` feeding such an op (e.g. ``start + arange`` or
# ``arange < end`` for the bounds mask) still describes a per-lane coordinate,
# so we look *through* these to confirm the arange ultimately lands in a
# load/store index (or its mask).
def _iota_index_passthrough_target(target: object) -> bool:
    import torch

    name = getattr(target, "__name__", "")
    if name == "getitem":
        return True
    target_str = str(target)
    return any(
        op in target_str
        for op in (
            "add.",
            "sub.",
            "mul.",
            "div.",
            "lt.",
            "le.",
            "gt.",
            "ge.",
            "eq.",
            "ne.",
            "remainder.",
            "bitwise_and.",
            "bitwise_or.",
            "__and__",
            "__or__",
            "expand.",
            "unsqueeze.",
            "view.",
            "reshape.",
            "_unsafe_view.",
            "convert_element_type.",
            "_to_copy.",
        )
    ) or target in (
        torch.ops.aten.expand.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
    )


def _is_memory_op_index_user(source_node: Node, user: Node) -> bool:
    """True when ``source_node`` appears in a load/store's index list."""
    from ...language import memory_ops

    if user.op != "call_function" or user.target not in (
        memory_ops.load,
        memory_ops.store,
    ):
        return False
    if len(user.args) < 2:
        return False
    index_arg = user.args[1]
    if not isinstance(index_arg, (list, tuple)):
        return False
    return any(entry is source_node for entry in index_arg)


def cute_free_arange_indexed_dim_key(
    source_node: Node,
    cg: GenerateAST,
    *,
    _visited: set[Node] | None = None,
) -> object | None:
    """Return a stable key for the tensor dim a free ``hl.arange`` indexes.

    The key is the (stringified) size of the tensor dimension the arange lands
    in. Two arange dims that address the *same* logical dimension (e.g. the load
    and store ``hl.arange(k)`` over a K-sized axis) yield the same key and
    therefore share one synthetic thread axis, while a cartesian ``row``/``col``
    pair addressing differently-sized dims gets distinct keys (distinct axes).
    Returns ``None`` when no load/store index consumer is found.
    """
    visited = set() if _visited is None else _visited
    if source_node in visited:
        return None
    visited.add(source_node)

    for user in source_node.users:
        key = _memory_op_indexed_dim_key(source_node, user)
        if key is not None:
            return key
        if user.op != "call_function":
            continue
        placeholder_key = _for_loop_placeholder_dim_key(source_node, user, cg, visited)
        if placeholder_key is not None:
            return placeholder_key
        if _iota_index_passthrough_target(user.target):
            downstream = cute_free_arange_indexed_dim_key(user, cg, _visited=visited)
            if downstream is not None:
                return downstream
    return None


def cute_free_arange_memory_index_positions(
    source_node: Node,
    *,
    _visited: set[Node] | None = None,
) -> list[tuple[Node, int]]:
    """Every ``(load/store node, index position)`` a free arange addresses."""
    visited = set() if _visited is None else _visited
    if source_node in visited:
        return []
    visited.add(source_node)
    positions: list[tuple[Node, int]] = []
    for user in source_node.users:
        if _is_memory_op_index_user(source_node, user):
            index_arg = user.args[1]
            assert isinstance(index_arg, (list, tuple))
            positions.extend(
                (user, position)
                for position, entry in enumerate(index_arg)
                if entry is source_node
            )
        elif user.op == "call_function" and _iota_index_passthrough_target(user.target):
            positions.extend(
                cute_free_arange_memory_index_positions(user, _visited=visited)
            )
    return positions


def _memory_op_indexed_dim_key(source_node: Node, user: Node) -> object | None:
    import torch
    from torch.fx.node import Node as FxNode

    from ...language import memory_ops

    if user.op != "call_function" or user.target not in (
        memory_ops.load,
        memory_ops.store,
    ):
        return None
    if len(user.args) < 2:
        return None
    index_arg = user.args[1]
    if not isinstance(index_arg, (list, tuple)):
        return None
    tensor_node = user.args[0]
    if not isinstance(tensor_node, FxNode):
        return None
    tensor_val = tensor_node.meta.get("val")
    if not isinstance(tensor_val, torch.Tensor):
        return None
    tensor_dim = 0
    for entry in index_arg:
        if entry is None:
            # ``None`` introduces a new broadcast dim; it does not consume a
            # tensor dimension.
            continue
        if entry is source_node:
            if tensor_dim >= tensor_val.ndim:
                return None
            # Key on (index position, dim size). The position disambiguates two
            # distinct free arange nodes that co-occur as different entries of a
            # load/store index list but address equal-sized dims (e.g. a square
            # cartesian ``out[arange(N), arange(N)]``): without the position they
            # would share one synthetic thread axis and only the diagonal would
            # be written. A single arange node reused across a load and a store
            # still resolves to one key (one axis), preserving the roundtrip.
            return (tensor_dim, str(tensor_val.shape[tensor_dim]))
        tensor_dim += 1
    return None


def _for_loop_placeholder_dim_key(
    source_node: Node,
    user: Node,
    cg: GenerateAST,
    visited: set[Node],
) -> object | None:
    from ..device_ir import ForLoopGraphInfo

    if (
        not _tracing_ops.is_for_loop_target(user.target)
        or not user.args
        or not isinstance(user.args[0], int)
    ):
        return None
    graph_info = cg.get_graph(user.args[0])
    if not isinstance(graph_info, ForLoopGraphInfo):
        return None
    for placeholder, outer_node in zip(
        graph_info.graph.find_nodes(op="placeholder"),
        graph_info.node_args,
        strict=True,
    ):
        if outer_node is source_node:
            key = cute_free_arange_indexed_dim_key(placeholder, cg, _visited=visited)
            if key is not None:
                return key
    return None


def cute_free_arange_compacted_tile_begin_factor(
    source_node: Node,
    cg: GenerateAST,
) -> tuple[int, int] | None:
    """Detect ``out[tile.begin + hl.arange(block // F)] = compacted_tile``.

    Returns ``(block_id, factor)`` when ``source_node`` is a free ``hl.arange``
    whose only consumer is an ``add(arange, tile.begin)`` that feeds a load/store
    index list, and whose length is the tile's block size divided by a constexpr
    factor ``F`` (i.e. the arange addresses a *compacted* sub-block tile). The
    arange must then resolve to the tile-LOCAL lane ``lane // F`` rather than the
    global ``index_var // F``: the global form already folds the tile's offset in,
    so adding ``tile.begin`` again double-counts it.

    Returns ``None`` (a strict no-op) unless the whole pattern matches, so every
    already-supported arange keeps its existing resolution.
    """
    import torch

    fake_val = source_node.meta.get("val")
    if not isinstance(fake_val, torch.Tensor) or fake_val.ndim != 1:
        return None
    factor = _block_split_factor(fake_val.shape[0])
    if factor is None:
        return None
    block_id, _ = factor

    users = list(source_node.users)
    if len(users) != 1:
        return None
    (add_node,) = users
    if (
        add_node.op != "call_function"
        or add_node.target is not torch.ops.aten.add.Tensor
    ):
        return None

    other = _add_sibling(add_node, source_node)
    if other is None or not _is_tile_begin_node(other, block_id):
        return None
    if not _add_feeds_memory_index(add_node):
        return None
    return factor


def _block_split_factor(length: int | torch.SymInt) -> tuple[int, int] | None:
    """Return ``(block_id, factor)`` when the extent is ``block // F``."""
    from torch.utils._sympy.functions import FloorDiv

    if not isinstance(length, torch.SymInt):
        return None
    expr = length._sympy_()
    if not isinstance(expr, FloorDiv) or len(expr.args) != 2:
        return None
    base, divisor = expr.args
    if not isinstance(base, sympy.Symbol) or not isinstance(divisor, sympy.Integer):
        return None
    factor = int(divisor)
    if factor < 2:
        return None
    block_id = CompileEnvironment.current().get_block_id(base)
    if block_id is None:
        return None
    return block_id, factor


def _unpacked_tile(src: torch.Tensor, dim: int, out: torch.Tensor) -> int | None:
    """The tile B of a reshape from [..., B // F, F, ...] to [..., B, ...].

    The packed index uses B's local coordinate divided by F
    (``_get_dim_local_coord``). Keep that owner without equating the two
    positions or propagating a mask across the merge.
    """
    split = _block_split_factor(src.size(dim))
    if split is None:
        return None
    block, factor = split
    env = CompileEnvironment.current()
    if not env.block_sizes[block].is_tile:
        return None
    for i, size in enumerate(out.shape):
        if env.get_block_id(size) == block and env.known_equal(
            math.prod(src.shape[dim + 1 :]), factor * math.prod(out.shape[i + 1 :])
        ):
            return block
    return None


def _add_sibling(add_node: Node, source_node: Node) -> Node | None:
    from torch.fx.node import Node as FxNode

    siblings = [
        arg
        for arg in add_node.args
        if isinstance(arg, FxNode) and arg is not source_node
    ]
    if len(siblings) != 1:
        return None
    return siblings[0]


def _is_tile_begin_node(node: Node, block_id: int) -> bool:
    """True when ``node`` is (a scalar arithmetic derivative of) ``tile.begin``.

    The store base may pre-scale the begin to match a compacted output, e.g.
    ``out[tile.begin // F + arange]``. We unwrap integer ``floordiv``/``mul``/
    ``add`` chains whose tensor operand is the tile's ``tile_begin`` for the same
    block id so both ``tile.begin + arange`` and ``tile.begin // F + arange``
    qualify.
    """
    import operator

    import torch
    from torch.fx.node import Node as FxNode

    from ...language.tile_ops import tile_begin
    from ..compile_environment import CompileEnvironment

    if node.op != "call_function" or not node.args:
        return False

    if node.target is tile_begin:
        tile_arg = node.args[0]
        if not isinstance(tile_arg, FxNode):
            return False
        tile_val = tile_arg.meta.get("val")
        if not isinstance(tile_val, torch.SymInt):
            return False
        return CompileEnvironment.current().get_block_id(tile_val) == block_id

    scalar_arith = {
        torch.ops.aten.floor_divide.default,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
        operator.floordiv,
        operator.mul,
        operator.add,
        operator.sub,
    }
    if node.target in scalar_arith:
        return any(
            isinstance(arg, FxNode) and _is_tile_begin_node(arg, block_id)
            for arg in node.args
        )
    return False


def _add_feeds_memory_index(add_node: Node) -> bool:
    from ...language import memory_ops

    for user in add_node.users:
        if (
            user.op == "call_function"
            and user.target in (memory_ops.load, memory_ops.store)
            and len(user.args) >= 2
            and isinstance(user.args[1], (list, tuple))
            and any(entry is add_node for entry in user.args[1])
        ):
            return True
    return False


_LANE_PASSTHROUGH_TARGETS = frozenset(
    {
        _tracing_ops._new_var,
        torch.ops.aten._to_copy.default,
        torch.ops.aten.clone.default,
        torch.ops.aten.detach.default,
    }
)

_FILL_TARGETS = frozenset({creation_ops.full, torch.ops.aten.full.default})


def _is_fill_off_every_tile(node: Node, dim: int) -> bool:
    """Whether ``node`` is a fill (``hl.zeros``, ``hl.full``) whose dim
    ``dim`` runs along no tile: its size there holds no tile's block size.
    A fill sized by a tile (``hl.zeros([tile])``) stands on that tile's
    thread axis as any value of the tile does.
    """
    if node.target not in _FILL_TARGETS:
        return False
    size = node.meta["val"].shape[dim]
    if not isinstance(size, torch.SymInt):
        return True
    expr = _symint_expr(size)
    env = CompileEnvironment.current()
    return expr is not None and not any(
        env.get_block_id(symbol) is not None for symbol in expr.free_symbols
    )


def _is_elementwise(target: object) -> bool:
    """The ops PyTorch tags as pointwise, but for the seeded random ones and
    those that write into an operand: each element of the result is computed
    from the operands' elements at that place."""
    return (
        isinstance(target, torch._ops.OpOverload)
        and torch.Tag.pointwise in target.tags
        and torch.Tag.nondeterministic_seeded not in target.tags
        and not target._schema.is_mutable
    )


class FreeArangeLanes:
    """The positional coordinates of ranges and stacked values in a device function.

    The slots of an access are the dims of its *value*. A tensor index contributes
    the dims given by index_axes (possibly shared with other broadcast indices).
    A slice binds its slot to a reduction block. A tile binds its own slot, even
    when a range on a different slot is just as long. A broadcast operand
    contributes no coordinate along the dim it broadcasts over.

    Union these positions before emitting any range. A carried variable
    joins its initial value, loop input, update and result. An operation
    with no rule ends that path, but cannot erase a position established
    by another use. Rewriting an access needs a stronger proof than placing
    its index (can_realign).
    """

    def __init__(self, cg: GenerateAST) -> None:
        from ..device_ir import IfGraphInfo
        from ..device_ir import RootGraphInfo
        from ..device_ir import codegen_node_order
        from ..matmul_utils import matmul_operand_indices
        from .cute_fx_walk import _resolve_for_loop_getitem
        from .cute_fx_walk import build_inner_outputs_index_from_graphs

        graphs = cg.codegen_graphs
        self._parent: dict[_Slot, _Slot] = {}
        self._users: dict[_Slot, list[_Slot]] = {}
        self._uniform: set[_Slot] = set()
        self._stack_dims: set[_Slot] = set()
        self._wide_indices: set[Node] = set()
        self._indexed: set[_Slot] = set()
        self._reductions: dict[_Slot, set[int]] = {}
        self._padded: dict[_Slot, int] = {}
        self._readback: dict[_Slot, int] = {}
        self._check_padding: set[_Slot] = set()
        self._contraction: set[_Slot] = set()
        self._matrix_axes: set[_Slot] = set()
        self._matrix_operands = matmul_operand_indices()
        self._branch_results: dict[object, set[int]] = {}
        self._anchors: dict[_Slot, int | None] = {}
        self._unknown: set[_Slot] = set()
        self._ranges: dict[_Slot, list[Node]] = {}
        self._blocks: dict[_Slot, set[int | None]] = {}
        self._separate: dict[_Slot, set[int]] = {}
        self._aliases: dict[_Slot, _Slot] = {}
        self._shared: set[_Slot] = set()
        self.can_realign = True
        outputs = build_inner_outputs_index_from_graphs(graphs)
        captures: dict[tuple[Node, Node], list[Node]] = {}
        returned: set[Node] = set()
        by_id = {info.graph_id: info for info in graphs}
        ranges: list[Node] = []

        def capture(call: Node, graph_id: object, args: object) -> None:
            if not isinstance(graph_id, int) or not isinstance(args, (list, tuple)):
                return
            params = by_id[graph_id].graph.find_nodes(op="placeholder")
            for arg, param in zip(args, params, strict=False):
                if isinstance(arg, Node):
                    self._align(param, arg)
                    if call.target is _tracing_ops._if:
                        self._mark_uniform(param)
                    else:
                        captures.setdefault((call, arg), []).append(param)

        def result(use: Node) -> Node | None:
            call, index = use.args[:2]
            if not isinstance(call, Node) or not isinstance(index, int):
                return None
            if call.target is _tracing_ops._if:
                info = by_id[cast("int", call.args[1])]
                assert isinstance(info, IfGraphInfo)
                source = info.result_source(call, index)
                if isinstance(source, tuple):
                    graph_id, slot = source
                    return outputs[graph_id][slot]
                return source
            if call.target is _tracing_ops._while_loop:
                return outputs[cast("int", call.args[1])][index]
            return _resolve_for_loop_getitem(use, outputs)

        # Visit inputs before their captures and branch outputs before
        # the corresponding getitems, so copies of a fill stay uniform.
        roots = [i.graph_id for i in graphs if isinstance(i, RootGraphInfo)]
        for _, node in codegen_node_order(graphs, roots, repeat_conditions=False):
            if node.op != "call_function":
                continue
            if node.target is torch.ops.prims.iota.default:
                ranges.append(node)
            elif _tracing_ops.is_for_loop_target(node.target):
                capture(node, node.args[0], node.args[3])
            elif node.target is _tracing_ops._if:
                capture(node, node.args[1], node.args[3])
                capture(node, node.args[2], node.args[4])
            elif node.target is _tracing_ops._while_loop:
                capture(node, node.args[0], node.args[2])
                capture(node, node.args[1], node.args[2])
            elif (
                node.target is operator.getitem and (source := result(node)) is not None
            ):
                returned.add(source)
                self._align(node, source)
                self._mark_uniform(node)
                # Even if the initial value is constant, the next
                # iteration's placeholders read the previous update.
                call = node.args[0]
                assert isinstance(call, Node)
                for phi in node.users:
                    if phi.target is _tracing_ops._phi and phi.args[1] is node:
                        initial = phi.args[0]
                        if isinstance(initial, Node):
                            for param in captures.get((call, initial), ()):
                                self._align(param, source)
            else:
                self._visit(node)
        for items in outputs.values():
            for item in items:
                if (
                    item is not None
                    and item not in returned
                    and isinstance(value := item.meta.get("val"), torch.Tensor)
                ):
                    self._unknown.update((item, dim) for dim in range(value.ndim))
        for node in ranges:
            self._ranges.setdefault(self._find((node, 0)), []).append(node)
        for slot, block in self._anchors.items():
            self._blocks.setdefault(self._find(slot), set()).add(block)
        self._indexed = {self._find(slot) for slot in self._indexed}
        self._unmodeled = {self._find(slot) for slot in self._unknown}
        self._stack_dims = {self._find(slot) for slot in self._stack_dims}
        self._contraction = {self._find(slot) for slot in self._contraction}
        self._matrix_axes = {self._find(slot) for slot in self._matrix_axes}
        if self._ranges:
            self._plan(cg)

    def _plan(self, cg: GenerateAST) -> None:
        # A reduction needs all of its lanes. An exact-width range also
        # takes them ahead of a shorter range whose padding happens to fit.
        env = CompileEnvironment.current()
        reserved: dict[_Slot, set[int]] = {}
        for slot, blocks in self._reductions.items():
            reserved.setdefault(self._find(slot), set()).update(blocks)
        self._check_padding = self._unmodeled.union(reserved)
        for root, sources in self._ranges.items():
            for source in sources:
                if (
                    block := env.resolve_block_id(source.meta["val"].size(0))
                ) is not None:
                    reserved.setdefault(root, set()).add(block)
        # Dims of one value or access may never take each other's coordinates.
        groups: dict[Node, list[_Slot]] = {}
        for slot in self._parent:
            groups.setdefault(slot[0], []).append(self._find(slot))
        peers: dict[_Slot, set[_Slot]] = {}
        together: set[_Slot] = set()
        for node, group in groups.items():
            lanes = [root for root in group if root in self._ranges]
            if not lanes:
                continue
            if len(lanes) > 1:
                together.update(lanes)
            if (
                node.target is operator.getitem
                and isinstance(call := node.args[0], Node)
                and call.target is _tracing_ops._if
            ):
                for root in lanes:
                    self._branch_results.setdefault(root, set()).add(id(call))
            for root in lanes:
                if group.count(root) > 1:
                    self._shared.add(root)
                for other in group:
                    if other != root:
                        peers.setdefault(root, set()).add(other)
                        separate = self._separate.setdefault(root, set())
                        separate.update(reserved.get(other, ()))
                        separate.update(
                            b for b in self._blocks.get(other, ()) if b is not None
                        )
            # The broadcast-store rewrite also compares the last dim of
            # whole index entries. It needs its stronger, one-dimensional
            # proof for reindexing a load through a different expression.
            if (
                node in self._wide_indices
                or node.target in VIEW_TARGETS
                or node.target is _tracing_ops._phi
                or node.target in self._matrix_operands
                or node.target in ATOMIC_OPS
            ):
                self.can_realign = False
        self._plan_padding(cg, peers)
        # A single free position can reuse the tile it reads back if
        # every position beside it is known and uses a different block.
        free = self._ranges.keys() - self._blocks.keys()
        if len(free) == 1:
            (root,) = free
            if (
                root not in self._stack_dims
                and root not in self._check_padding
                and root not in self._matrix_axes
                and all(self.block(*peer) is not None for peer in peers.get(root, ()))
                and (block := self._readback_block(root)) is not None
            ):
                self._readback[root] = block

        # Disjoint uses of one width in a graph (two independent copies,
        # for instance) can reuse one axis. Giving each its own would run
        # both stores on their product, with duplicate writers.
        reuse: dict[tuple[torch.fx.Graph, int], _Slot] = {}
        for root, sources in self._ranges.items():
            if root in self._unmodeled or root in self._blocks:
                self.can_realign = False
                continue
            source = sources[0]
            length = source.meta["val"].size(0)
            if (
                root not in together
                and isinstance(length, int)
                and all(n.graph is source.graph for n in sources)
            ):
                self._aliases[root] = reuse.setdefault((source.graph, length), root)

    def _plan_padding(self, cg: GenerateAST, peers: dict[_Slot, set[_Slot]]) -> None:
        from ..reduction_strategy import PersistentReductionStrategy

        env = CompileEnvironment.current()
        strategies = cg.device_function.tile_strategy.block_id_to_strategy
        # Plan optional uses together, giving later ranges (usually the
        # contiguous axis) first choice. The stack selector can be emitted
        # before any of these ranges, and must see the same decision.
        persistent = {
            block
            for ids, strategy in strategies.items()
            if len(ids) == 1 and isinstance(strategy, PersistentReductionStrategy)
            for block in ids
        }
        # A full slice can take the thread axis of a reduction whose
        # block has another ID. Treat every borrower as using that axis,
        # even when the range is planned after the reductions.
        owner = {
            ids[0]: strategy._cute_axis_partner.block_index
            for ids, strategy in strategies.items()
            if len(ids) == 1
            and isinstance(strategy, PersistentReductionStrategy)
            and strategy._cute_axis_partner is not None
        }
        for root, sources in reversed(self._ranges.items()):
            length = sources[0].args[0]
            if (
                root in self._blocks
                or root in self._contraction
                or root not in self._indexed
                or not isinstance(length, int)
                or length <= 1
                or any(
                    not isinstance(n.args[0], int) or n.args[0] != length
                    for n in sources
                )
                or env.resolve_block_id(length) is not None
            ):
                continue
            block = env.resolve_block_id(next_power_of_2(length))
            if (
                block is None
                and root in self._stack_dims
                and root not in self._check_padding
                and len(persistent) == 1
            ):
                # The stack selects a member after the reduction. Even
                # a shorter stack can use these lanes, each member once.
                (candidate,) = persistent
                extent = env.block_sizes[candidate].size
                if isinstance(extent, int) and extent > length:
                    block = candidate
            if (
                block is None
                or (block not in persistent and root not in self._check_padding)
                or any(
                    owner.get(block, block) == owner.get(peer, peer)
                    for peer in self._separate.get(root, ())
                )
            ):
                continue
            self._padded[root] = block
            for other in peers.get(root, ()):
                self._separate.setdefault(other, set()).add(block)

    def branch_path(
        self, root: object, path: list[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        """The branch scope of the position, including uses after a join.

        Values returned from opposite arms can be different dimensions
        of one store. Their axes are live together outside the branch.
        """
        escapes = self._branch_results.get(root, ())
        for i, (call, _) in enumerate(path):
            if call in escapes:
                return path[:i]
        return list(path)

    def root(self, node: Node, dim: int = -1) -> _Slot | None:
        """The synthetic lane of this dim, if it has one."""
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor) or not value.ndim:
            return None
        slot = node, dim % value.ndim
        if slot not in self._parent:
            return None
        root = self._find(slot)
        if (
            root not in self._ranges
            or root in self._blocks
            or root not in self._indexed
            or root in self._contraction
        ):
            return None
        if root in self._shared:
            raise exc.BackendUnsupported(
                "cute",
                "two dims of one value or load/store share a free hl.arange "
                "lane; the SIMT lowering addresses one lane coordinate per "
                "thread axis",
            )
        return self._aliases.get(root, root)

    def shares_range(self, node: Node) -> bool:
        """Whether another range provides the same free memory position."""
        return (
            self.root(node) is not None and len(self._ranges[self._find((node, 0))]) > 1
        )

    def indexes_matrix_operand(self, node: Node) -> bool:
        """Whether the scalar dot fallback also needs its operand collision check."""
        return self._find((node, 0)) in self._matrix_axes

    def block(self, node: Node, dim: int) -> int | None:
        """The unique block that a value dim meets positionally."""
        blocks = self._blocks.get(self._find((node, dim)))
        if blocks is not None and len(blocks) == 1:
            return next(iter(blocks))
        return None

    def is_stack_dim(self, node: Node, dim: int) -> bool:
        return self._find((node, dim)) in self._stack_dims

    def padded_block(
        self, cg: GenerateAST, node: Node, dim: int, size: int
    ) -> int | None:
        """The persistent block the whole position can reuse, if any.

        A reduction *of* this range needs the separate proof that the
        reduction itself will mask its padding. An independent index only
        needs its positional bound, which follows it across graph edges.
        """
        root = self._find((node, dim))
        block = self._padded.get(root)
        if block is None:
            return None
        # A persistent block can be active during generation of every
        # phase of a barrier kernel, but belong to another grid's layout.
        grid = cg.current_grid_state
        dispatch = cg.device_function.tile_strategy
        strategy = dispatch.block_id_to_strategy.get((block,))
        if strategy is None or (
            grid is not None
            and not dispatch.strategies_can_coexecute(grid.strategy, strategy)
        ):
            return None
        if root in self._check_padding:
            if not all(
                cute_padded_range_reduction_block(cg, source, size) == block
                for source in self._ranges[root]
            ):
                del self._padded[root]
                return None
            self._check_padding.remove(root)
        return block

    def record_coordinate(
        self, cg: GenerateAST, node: Node, block: int | None, bound: str | None
    ) -> None:
        """Record the bound on dims that read this range, even through a gather.
        Unlike the lane relation this follows the edges only downstream.
        Sharing a position with a range doesn't make a fill vary along it.
        """
        coordinates = cute_codegen_state(cg).range_coordinates
        pending = [(node, 0)]
        while pending:
            slot = pending.pop()
            if coordinates.get(slot) != (block, bound):
                coordinates[slot] = block, bound
                pending.extend(self._users.get(slot, ()))

    def _readback_block(self, root: _Slot) -> int | None:
        """A gather of a tile just stored, with a range in place of one tile index."""
        for (store, dim), block in self._anchors.items():
            if (
                store.target is not memory_ops.store
                or block is None
                or block in self._separate.get(root, ())
            ):
                continue
            tensor, indices = store.args[:2]
            if not isinstance(tensor, Node) or not isinstance(indices, (list, tuple)):
                continue
            # A scalar consumes a subscript position but no value dim.
            # None inserts a unit axis with no tile to check.
            positions = subscript_value_dims(indices)
            if any(
                self._anchors.get((store, axis)) is None
                for entry, dims in zip(indices, positions, strict=True)
                if entry is not None
                for axis in dims
            ):
                continue
            pos = positions.index((dim,))
            for load in tensor.users:
                if (
                    load.target is memory_ops.load
                    and load > store
                    and load.args[0] is tensor
                    and isinstance(at := load.args[1], (list, tuple))
                    and len(at) == len(indices)
                    and at[:pos] == indices[:pos]
                    and at[pos + 1 :] == indices[pos + 1 :]
                    and isinstance(entry := at[pos], Node)
                    and isinstance(value := entry.meta.get("val"), torch.Tensor)
                    and value.ndim == 1
                    and self._find((entry, 0)) == root
                ):
                    return block
        return None

    def stored_grid_axis(self, cg: GenerateAST, node: Node, length: int) -> int | None:
        """Reuse the threads of a complete tile with one thread per element.

        A serial range loop over pairs after a tile store would interleave
        the writes with reads of other lanes of the same tile. Give each
        pair one of the tile's threads and mask off the surplus threads.
        """
        root = self._find((node, 0))
        block = self._readback.get(root)
        grid = cg.current_grid_state
        if block is None or grid is None:
            return None
        width = cg.device_function.resolved_block_size(block)
        extent = CompileEnvironment.current().block_sizes[block].size
        if (
            not isinstance(width, int)
            or width < length
            or not isinstance(extent, int)
            or extent != width
            or (axis := grid.block_thread_axes.get(block)) is None
            or grid.thread_axis_sizes.get(axis) != width
            or any(
                not isinstance(n.args[0], int) or n.args[0] != length
                for n in self._ranges[root]
            )
        ):
            return None
        return block

    def unused_grid_axis(self, cg: GenerateAST, node: Node, length: int) -> int | None:
        """Keep a grid axis that solely distributes this range.

        A one-tile grid can leave its tile completely unused and index
        everything with ranges. Its one free position can already run on
        that grid axis, including several broadcast indices at the same
        position. A new synthetic axis would refuse such a pair.
        """
        from ..tile_strategy import _stepped_grid_block

        grid = cg.current_grid_state
        if grid is None or len(grid.block_ids) != 1:
            return None
        (block,) = grid.block_ids
        if (
            not isinstance(size := cg.device_function.resolved_block_size(block), int)
            or size != length
            or _stepped_grid_block(block, length)
            or block in self._anchors.values()
        ):
            return None
        root = self._find((node, 0))
        if (
            root in self._stack_dims
            or self._ranges.keys() - self._blocks.keys() != {root}
            or any(source.graph is not node.graph for source in self._ranges[root])
        ):
            return None
        env = CompileEnvironment.current()
        extent = env.block_sizes[block].size
        if not isinstance(extent, (int, torch.SymInt)) or not env.known_equal(
            extent, length
        ):
            return None
        if any(
            isinstance(size := other.meta.get("val"), torch.SymInt)
            and env.get_block_id(size) == block
            for other in node.graph.nodes
        ):
            return None
        return block

    def beside(self, node: Node, block: int, dim: int = 0) -> bool:
        """Whether another dim of a value or access uses this block."""
        return block in self._separate.get(self._find((node, dim)), ())

    def _find(self, slot: _Slot) -> _Slot:
        parent = self._parent.setdefault(slot, slot)
        while parent != slot:
            grandparent = self._parent[parent]
            self._parent[slot] = grandparent
            slot, parent = parent, grandparent
        return slot

    def _union(self, result: _Slot, source: _Slot) -> None:
        # A fill reused in independent computations cannot join their
        # positions. Its dims that run on a tile still bind that tile.
        if source in self._uniform:
            return
        self._users.setdefault(source, []).append(result)
        self._parent[self._find(result)] = self._find(source)

    def _align(
        self,
        node: Node,
        arg: object,
        rank: int | None = None,
        *,
        contract: int | None = None,
    ) -> None:
        """Meet non-broadcast positions from the right, skipping a contraction."""
        if not isinstance(arg, Node) or not isinstance(
            value := arg.meta.get("val"), torch.Tensor
        ):
            return
        if rank is None:
            out = node.meta.get("val")
            if not isinstance(out, torch.Tensor):
                return
            rank = out.ndim
        env = CompileEnvironment.current()
        for i in range(1, min(rank, value.ndim) + 1):
            if i == contract:
                self._contraction.add((arg, value.ndim - i))
                continue
            if not env.known_equal(value.shape[-i], 1) and not env.known_equal(
                value.stride(-i), 0
            ):
                self._union((node, rank - i), (arg, value.ndim - i))

    def _mark_uniform(self, node: Node) -> None:
        # No operand has elements of its own along this dim.
        if isinstance(value := node.meta.get("val"), torch.Tensor):
            self._uniform.update(
                (node, dim)
                for dim in range(value.ndim)
                if (node, dim) not in self._parent
            )

    def _visit(self, node: Node) -> None:
        from ..inductor_lowering import ReductionLowering

        target = node.target
        if target in (torch.ops.aten.sym_size.int, torch.ops.aten.sym_stride.int):
            return
        if (
            target in (memory_ops.load, memory_ops.store) or target in ATOMIC_OPS
        ) and self._access(node):
            return
        value = node.meta.get("val")
        if isinstance(lowering := node.meta.get("lowering"), ReductionLowering):
            for arg in node.all_input_nodes:
                if not isinstance(src := arg.meta.get("val"), torch.Tensor):
                    continue
                reduced = lowering._get_reduction_dims(node.meta["orig_node"], src)
                kept = isinstance(value, torch.Tensor) and value.ndim == src.ndim
                axis = 0
                for dim in range(src.ndim):
                    if dim in reduced:
                        self._reductions.setdefault((arg, dim), set()).add(
                            lowering.block_index
                        )
                        axis += kept
                    else:
                        self._union((node, axis), (arg, dim))
                        axis += 1
            return
        if isinstance(value, torch.Tensor):
            if target in _FILL_TARGETS:
                for dim, size in enumerate(value.shape):
                    if _is_fill_off_every_tile(node, dim):
                        self._uniform.add((node, dim))
                    else:
                        self._anchors[node, dim] = (
                            CompileEnvironment.current().get_block_id(size)
                        )
                return
            if (operands := self._matrix_operands.get(target)) is not None:
                from ...language import matmul_ops

                # M and N (and any batch axes) keep their positions. The
                # contraction lowering owns K and any scale layout.
                lhs, rhs = operands
                self._align(node, node.args[lhs], contract=1)
                self._align(node, node.args[rhs], contract=2)
                for pos, arg in enumerate(node.args):
                    if pos in operands or not isinstance(arg, Node):
                        continue
                    if target is matmul_ops.dot_scaled and pos in (1, 4):
                        if isinstance(scale := arg.meta.get("val"), torch.Tensor):
                            self._contraction.update(
                                (arg, i) for i in range(scale.ndim)
                            )
                    else:
                        self._align(node, arg)
                self._matrix_axes.update((node, i) for i in range(value.ndim))
                return
            pointwise = _is_elementwise(target) or any(
                _is_pointwise_part(arg, node) for arg in node.all_input_nodes
            )
            if (
                target in _LANE_PASSTHROUGH_TARGETS
                or target in (_tracing_ops._phi, _tracing_ops._mask_to)
                or pointwise
            ):
                for arg in node.all_input_nodes:
                    self._align(node, arg)
                if target is not _tracing_ops._mask_to:
                    self._mark_uniform(node)
                return
            if target is torch.ops.aten.stack.default:
                dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
                assert isinstance(dim, int)
                dim %= value.ndim
                self._stack_dims.add((node, dim))
                for arg in node.all_input_nodes:
                    for i in range(value.ndim - 1):
                        self._union((node, i + (i >= dim)), (arg, i))
                return
            source = node.args[0] if node.args else None
            if isinstance(source, Node) and isinstance(
                src := source.meta.get("val"), torch.Tensor
            ):
                pairs = _view_axes(node, src, value)
                if target in VIEW_TARGETS or target in (
                    torch.ops.aten.squeeze.default,
                    torch.ops.aten.squeeze.dim,
                ):
                    # A merge or split can change the coordinates. Keep
                    # only individually preserved dims of a reshape.
                    pairs = []
                    for old in range(src.ndim):
                        axes = list(_range_axes(source, old, node))
                        if len(axes) == 1:
                            pairs.append((old, axes[0]))
                        else:
                            self._unknown.add((source, old))
                            if (owner := _unpacked_tile(src, old, value)) is not None:
                                self._anchors.setdefault((source, old), owner)
                    kept = {new for _, new in pairs}
                    self._unknown.update(
                        (node, i) for i in range(value.ndim) if i not in kept
                    )
                if pairs is not None:
                    env = CompileEnvironment.current()
                    for old, new in pairs:
                        if (source, old) in self._uniform or env.known_equal(
                            src.size(old), 1
                        ):
                            self._uniform.add((node, new))
                        else:
                            self._union((node, new), (source, old))
                    return
        for arg in (node, *node.all_input_nodes):
            if isinstance(val := arg.meta.get("val"), torch.Tensor):
                self._unknown.update((arg, dim) for dim in range(val.ndim))

    def _access(self, node: Node) -> bool:
        tensor, index = node.args[:2]
        if not (
            isinstance(tensor, Node)
            and isinstance(tensor_value := tensor.meta.get("val"), torch.Tensor)
            and isinstance(index, (tuple, list))
        ):
            return False
        rank, axes = index_axes(index)
        if node.target is memory_ops.load and node.meta["val"].ndim != rank:
            return False
        env = CompileEnvironment.current()
        tensor_dim = 0
        for pos, (entry, dims) in enumerate(
            zip(index, subscript_value_dims(index), strict=True)
        ):
            if entry is None:
                continue
            if pos in axes and isinstance(entry, Node):
                if len(axes[pos]) != 1:
                    self._wide_indices.add(entry)
                for dim, axis in enumerate(axes[pos]):
                    if env.known_equal(entry.meta["val"].size(dim), 1):
                        continue
                    if axis is None:
                        self._unknown.add((entry, dim))
                    else:
                        self._union((node, axis), (entry, dim))
                        if node.target not in ATOMIC_OPS:
                            self._indexed.add((node, axis))
            elif dims:
                slot = (node, dims[0])
                if isinstance(entry, slice):
                    # Bounds may still be FX nodes in the subscript.
                    raw = torch.fx.map_arg(entry, lambda n: n.meta["val"])
                    size = compute_slice_size(raw, tensor_value.shape[tensor_dim])
                    block = env.get_block_id(size)
                    if block is None:
                        candidates = [
                            b.block_id
                            for b in env.block_sizes
                            if b.reduction
                            and isinstance(b.size, (int, torch.SymInt))
                            and env.known_equal(b.size, size)
                        ]
                        block = candidates[0] if len(candidates) == 1 else None
                    self._anchors[slot] = block
                elif isinstance(entry, Node):
                    self._anchors[slot] = env.get_block_id(entry.meta["val"])
            tensor_dim += 1
        operands = (
            (*node.args[2:-2], atomic_extra_mask(node.args))
            if node.target in ATOMIC_OPS
            else node.args[2:4]
        )
        for operand in operands:
            self._align(node, operand, rank)
        return True


def cute_free_arange_lanes(cg: GenerateAST) -> FreeArangeLanes:
    """The kernel's :class:`FreeArangeLanes`, built on first use."""
    state = cute_codegen_state(cg)
    if state.free_arange_lanes is None:
        state.free_arange_lanes = FreeArangeLanes(cg)
    return state.free_arange_lanes


def cute_arange_index_source(
    node: object, memo: dict[Node, Node | None] | None = None
) -> Node | None:
    """The ``hl.arange`` iota that index ``node`` is computed lane-wise from.

    Pointwise ops on a range (``cols * 2 + 1``) keep its lanes, and so does a
    view of it in its own shape (``LANE_PRESERVING_OPS``), as
    ``_padded_iota_dims`` follows them for Triton and the roller.  ``memo``
    holds the sources of the nodes one walk has met, which it would otherwise
    walk once per path (``_arange_index_source_once``).
    """
    if not isinstance(node, Node):
        return None
    if node.target is torch.ops.prims.iota.default:
        return node
    if memo is None:
        memo = {}
    value = node.meta.get("val")
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim != 1
        or not isinstance(node.target, torch._ops.OpOverload)
        or (
            torch.Tag.pointwise not in node.target.tags
            and node.target not in LANE_PRESERVING_OPS
        )
    ):
        return None
    sources = {
        _arange_index_source_once(arg, memo)
        for arg in node.all_input_nodes
        if isinstance(arg_value := arg.meta.get("val"), torch.Tensor) and arg_value.ndim
    }
    if len(sources) != 1 or (source := sources.pop()) is None:
        return None
    source_value = source.meta.get("val")
    if not isinstance(
        source_value, torch.Tensor
    ) or not CompileEnvironment.current().known_equal(
        source_value.size(0), value.size(0)
    ):
        return None
    return source


def _arange_index_source_once(node: Node, memo: dict[Node, Node | None]) -> Node | None:
    """``cute_arange_index_source`` of a node one walk reaches, computed once:
    a value read along several paths (``row + row * 0.5``) would otherwise be
    walked once per path."""
    if node not in memo:
        memo[node] = cute_arange_index_source(node, memo)
    return memo[node]


# Memory ops whose ``args[1]`` subscript ``_cute_combined_mask`` bounds.
_INDEXED_MEMORY_OPS = frozenset({memory_ops.load, memory_ops.store, *ATOMIC_OPS})


def _padded_range_uses(node: Node, length: int) -> tuple[bool, bool, bool]:
    """``(escapes, reduced, untraced)`` for the padded range ``node`` of
    ``length``.

    The walk follows the values that carry the range's lanes (a dim of the
    range's length or of its padded size) from the range: ``escapes`` when one
    reaches a loop or branch body, which reads it through a placeholder past
    which neither the masks of ``padded_range_blocks`` nor
    ``cute_padded_range_length`` trace it back to the range, or the graph's
    output; ``reduced`` when one feeds a value without those lanes, a
    reduction over them.  The walk stops there: a reduced scalar needs no mask
    wherever it goes (a loop-carried accumulator, an inner loop's operand).
    ``untraced`` when a load, store or atomic indexes by one that
    ``cute_arange_index_source`` does not trace back to the range, so its
    address mask would lack the range's length.
    """
    padded = next_power_of_2(length)
    env = CompileEnvironment.current()

    def carries_lanes(value: torch.Tensor) -> bool:
        return any(
            env.known_equal(size, length) or env.known_equal(size, padded)
            for size in value.size()
        )

    escapes = reduced = False
    seen: set[Node] = set()
    stack = list(node.users)
    while stack:
        user = stack.pop()
        if user in seen:
            continue
        seen.add(user)
        if (
            user.op == "output"
            or _tracing_ops.is_for_loop_target(user.target)
            or user.target
            in (_tracing_ops._if, _tracing_ops._while_loop, _tracing_ops._phi)
        ):
            escapes = True
            continue
        value = user.meta.get("val")
        tensors = [
            item
            for item in (value if isinstance(value, (list, tuple)) else (value,))
            if isinstance(item, torch.Tensor)
        ]
        if tensors and not any(carries_lanes(tensor) for tensor in tensors):
            reduced = True
            continue
        stack.extend(user.users)
    sources: dict[Node, Node | None] = {}
    untraced = any(
        isinstance(index := user.args[1], (list, tuple))
        and any(
            isinstance(item, Node)
            and (item is node or item in seen)
            and cute_arange_index_source(item, sources) is not node
            for item in index
        )
        for user in seen
        if user.target in _INDEXED_MEMORY_OPS
    )
    return escapes, reduced, untraced


def cute_padded_range_reduction_block(
    cg: GenerateAST, source_node: Node, length: int | None
) -> int | None:
    """The persistent reduction dim whose lanes the range ``source_node`` of
    ``length`` takes.

    ``hl.arange(200)`` of a static extent that is not a power of two runs over
    256 lanes, and a load over it, ``hl.load(x, [i, hl.arange(200)])`` in a
    grid kernel, has the padded size 256, so a reduction over the load runs on
    the lanes of a reduction dim of 256 that the range does not name.  The
    range takes that dim's lanes, as Triton's ``tl.arange(0, 256)`` shares the
    reduction's: a synthetic lane loop of its own would wrap the reduction,
    which would then reduce 256 copies of one element each iteration.  The
    loads and stores over the range mask the lanes past its length
    (``CuteCodegenState.padded_range_blocks``), and so do the reductions of
    values computed from them (``cute_padded_range_length``).  The roller
    keeps such a dim persistent (``ReductionRoller.reads_padded_range``); a
    rolled one has no lanes outside its loop for a range that only meets it in
    a store.  A range whose lanes reach a loop or branch body
    (``_padded_range_uses``) is refused, as is a reduction of its lanes over a
    rolled dim: the lowering without the reduction's lanes would run the range
    on a lane loop of its own around the reduction.  So is one that a load or
    store indexes by in a form the masks cannot trace back to it, which keeps
    the lowering without the reduction's lanes when nothing reduces it.
    """
    if not isinstance(length, int) or length <= 1 or length == next_power_of_2(length):
        return None
    # A static extent resolves to the reduction dim of that size, if any.
    block_id = CompileEnvironment.current().resolve_block_id(next_power_of_2(length))
    if block_id is None:
        return None
    from ..reduction_strategy import PersistentReductionStrategy

    strategy = cg.device_function.tile_strategy.block_id_to_strategy.get((block_id,))
    if strategy is None:
        # No reduction over the dim is lowered in this function (it is the
        # dim of another root's reduction of that size): nothing here runs on
        # its lanes.
        return None
    escapes, reduced, untraced = _padded_range_uses(source_node, length)
    if (
        not escapes
        and not untraced
        and isinstance(strategy, PersistentReductionStrategy)
    ):
        return block_id
    # The lowering without the reduction's lanes runs the range on a synthetic
    # lane loop around the whole body, and a reduction over its padded size
    # inside that loop reduces one element per lane pass: whether the lanes
    # that reach a loop or branch body (or come out of one) feed it cannot be
    # traced past the placeholder.
    if escapes:
        cause = "its padded lanes reach a loop or branch body"
    elif reduced and untraced:
        cause = (
            "a load or store indexes by it in a form the length mask cannot "
            "trace back to it (an offset of a loaded index could leave the row)"
        )
    elif reduced:
        cause = "its lanes are reduced over a rolled dim of its padded size"
    else:
        return None
    raise exc.BackendUnsupported(
        "cute",
        f"an hl.arange of {length} in a kernel that reduces over its padded "
        f"size {next_power_of_2(length)}: {cause}",
    )


def _pads_to(iota: Node, size: object) -> bool:
    """Whether the range ``iota`` has a static length ``size`` pads."""
    length = iota.meta["val"].size(0)
    return (
        isinstance(length, int)
        and isinstance(size, int)
        and length != size
        and next_power_of_2(length) == size
    )


def cute_padded_range_length(
    cg: GenerateAST,
    reduction: Node,
    block_id: int,
    inputs: list[Node] | None = None,
) -> int | None:
    """The length of the padded range on the lanes of ``block_id``
    (``cute_padded_range_reduction_block``) whose values ``reduction`` reads
    (only through ``inputs``, when given), or None.

    The reduction runs over all of the dim's lanes, and an op between the
    masked load and the reduction can make the lanes past the range's length
    nonzero (``(v * 2 + 1).sum()``, an ``amax`` of negative values), so
    ``CutePersistentReductionEmitter`` masks them.  The walk follows the
    values on the dim's lanes back from the reduction to a load or store over
    the range: a range reduced away before (``hl.arange(200).sum()`` scaling
    a row) does not reach the lanes, nor does one indexing a load along
    another dim (``x[tile, rows, :].amax(-1)``, ``load_index_axes``).  A range
    of the dim's padded size that runs on other lanes, those of a reduction
    dim of its own length (``cols.sum()`` beside
    ``hl.load(x, [i, cols]).sum(-1)``) or a synthetic axis, is refused: the
    dim's lanes would reduce copies of one element.
    """
    bound = cute_codegen_state(cg).padded_range_blocks
    env = CompileEnvironment.current()
    size = env.block_sizes[block_id].size

    def on_lanes(value: Node) -> bool:
        val = value.meta.get("val")
        return isinstance(val, torch.Tensor) and any(
            env.resolve_block_id(size) == block_id for size in val.size()
        )

    def indexes_lanes(load: Node, axes: dict[int, list[int | None]], arg: Node) -> bool:
        # Whether ``arg`` indexes ``load`` along a dim on the lanes.
        val = load.meta["val"]
        index = load.args[1]
        assert isinstance(index, (list, tuple))
        return any(
            axis is not None and env.resolve_block_id(val.size(axis)) == block_id
            for position, item in enumerate(index)
            if item is arg
            for axis in axes.get(position, [None])
        )

    lengths: set[int] = set()
    seen: set[Node] = set()
    sources: dict[Node, Node | None] = {}
    stack = [
        arg
        for arg in (reduction.all_input_nodes if inputs is None else inputs)
        if on_lanes(arg)
    ]
    while stack:
        value = stack.pop()
        if value in seen:
            continue
        seen.add(value)
        axes = load_index_axes(value) if value.target is memory_ops.load else None
        for arg in value.all_input_nodes:
            iota = _arange_index_source_once(arg, sources)
            if (
                iota is not None
                and axes is not None
                and not indexes_lanes(value, axes, arg)
            ):
                continue
            if iota is not None and bound.get(iota) == block_id:
                lengths.add(iota.meta["val"].size(0))
            elif iota is not None and _pads_to(iota, size):
                raise exc.BackendUnsupported(
                    "cute",
                    "a reduction over the padded lanes of an hl.arange that does "
                    "not run on the reduction's lanes",
                )
            elif on_lanes(arg):
                stack.append(arg)
    if len(lengths) > 1:
        raise exc.BackendUnsupported(
            "cute", "a reduction of the lanes of padded ranges of different lengths"
        )
    return lengths.pop() if lengths else None
