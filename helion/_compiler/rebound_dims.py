"""Which dims of an op's operands meet which dims of its result.

An op that combines several tile values per element (a pointwise op, ``where``,
``stack``, ``hl.join``, ``hl.inline_asm_elementwise``, a tuple ``hl.reduce`` /
``hl.associative_scan``, a matmul's accumulator) pairs its operands' dims by
position.  ``rebound_operands`` names the operands it combines,
``rebound_consumer_dims`` the dims they are compared against, and
``operand_positions`` the result dim each operand dim meets.

A tile dim follows its tile's block id. ``rebound_block_dims`` lists the dims
of an operand that meet a dim of another tile, as in ``t + s[None, :]`` for
one value ``s`` per row of a square tile. ``renamed_tile_dims`` finds the same
in a view, and ``node_may_rebind_block_ids`` asks whether an op or a subscript
(``fx_subscript_dims``) can do so. Backend-neutral: CuTe's reshape and view
checks, its tcgen05 epilogues and prologues, and the literal-dim analyses
(``literal_dims``) read them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.fx.node import Node
from torch.fx.node import map_arg

from ..language.atomic_ops import ATOMIC_OPS
from ..language.creation_ops import full
from ..language.inline_asm_ops import inline_asm_elementwise
from ..language.matmul_ops import _dot_result_shape
from ..language.matmul_ops import dot as hl_dot
from ..language.memory_ops import load
from ..language.memory_ops import store
from ..language.reduce_ops import _reduce
from ..language.scan_ops import _associative_scan
from ..language.view_ops import join
from ..language.view_ops import subscript
from .compile_environment import CompileEnvironment
from .indexing_strategy import compute_slice_size
from .indexing_strategy import is_block_size_index
from .inductor_lowering import size1_reduction_positions

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .compile_environment import Config

# The reshape targets.
VIEW_TARGETS = frozenset(
    {
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.view.default,
    }
)
_VIEWS = VIEW_TARGETS | {
    torch.ops.aten.expand.default,
    torch.ops.aten.unsqueeze.default,
    subscript,
}
_FILLS = frozenset(
    {full, torch.ops.aten.full.default, torch.ops.aten.full_like.default}
)


def operand_positions(
    env: CompileEnvironment,
    value: torch.Tensor,
    consumer_sizes: Sequence[int | torch.SymInt],
    consumer_block_ids: Sequence[int | None],
    *,
    pointwise_placement: bool,
) -> list[int]:
    """The consumer dim each dim of ``value`` meets (see ``rebound_block_dims``).

    Right-aligned, so a negative position is a dim the consumer does not have;
    a lower-rank pointwise operand is placed as
    ``TileDispatch.broadcast_expand_dims`` places it, and a higher-rank one
    (the input of a reduction over extent-1 dims) as
    ``size1_reduction_positions`` places it.  A higher-rank operand that is
    no such input stays right-aligned.
    """
    if pointwise_placement and value.ndim > len(consumer_block_ids):
        positions = size1_reduction_positions(value.shape, consumer_sizes)
        if positions is not None:
            return positions
    offset = len(consumer_block_ids) - value.ndim
    if not (pointwise_placement and 0 < value.ndim < len(consumer_block_ids)):
        return [dim + offset for dim in range(value.ndim)]
    consumer_canonical = [
        None if block_id is None else env.canonical_block_id(block_id)
        for block_id in consumer_block_ids
    ]
    matched: list[int] = []
    used: set[int] = set()
    for size in value.shape:
        block_id = env.get_block_id(size)
        canonical = None if block_id is None else env.canonical_block_id(block_id)
        match = None
        if canonical is not None:
            match = next(
                (
                    position
                    for position, candidate in enumerate(consumer_canonical)
                    if position not in used and candidate == canonical
                ),
                None,
            )
        else:
            match = next(
                (
                    position
                    for position, candidate in enumerate(consumer_canonical)
                    if position not in used
                    and candidate is None
                    and env.known_equal(size, consumer_sizes[position])
                ),
                None,
            )
        if match is None:
            match = max(
                position
                for position in range(len(consumer_block_ids))
                if position not in used
            )
        matched.append(match)
        used.add(match)
    return sorted(matched)


def block_extent(env: CompileEnvironment, config: Config, block_id: int) -> int | None:
    """``block_id``'s extent under ``config`` (``None`` while it is symbolic)."""
    extent = env.block_sizes[env.canonical_block_id(block_id)].from_config(config)
    return extent if isinstance(extent, int) else None


# Custom lowerings that combine several tile operands per thread and so need
# ``check_pointwise_rebound_block_ids`` like a PointwiseLowering: where, stack,
# hl.join, hl.inline_asm_elementwise, the tuple forms of hl.reduce /
# hl.associative_scan (whose combine function pairs the inputs' elements) and
# the matmuls with an accumulator, which the SIMT fallback adds per thread.
REBOUND_CHECK_TARGETS = frozenset(
    {
        torch.ops.aten.where.self,
        torch.ops.aten.stack.default,
        join,
        inline_asm_elementwise,
        _reduce,
        _associative_scan,
        torch.ops.aten.addmm.default,
        torch.ops.aten.baddbmm.default,
        hl_dot,
        torch.ops.aten.gather.default,
    }
)


_MATMUL_WITH_ACCUMULATOR = frozenset(
    {torch.ops.aten.addmm.default, torch.ops.aten.baddbmm.default, hl_dot}
)


def rebound_operands(node: Node) -> list[Node]:
    """The operands of ``node`` whose elements are combined per thread.

    A matmul's lhs / rhs have their own layout logic; only its accumulator
    (``addmm(acc, ...)``, ``baddbmm(acc, ...)``, ``hl.dot(..., acc=acc)``) is
    added element-wise to the product.
    """
    if node.target in _MATMUL_WITH_ACCUMULATOR:
        if node.target is hl_dot:
            acc = node.args[2] if len(node.args) > 2 else node.kwargs.get("acc")
        else:
            acc = node.args[0] if node.args else None
        return [acc] if isinstance(acc, Node) else []
    if node.target is torch.ops.aten.gather.default:
        # The index is read per thread and selects along ``dim`` of the input
        # the thread addresses by its own block coordinates.
        index = node.args[2] if len(node.args) > 2 else node.kwargs.get("index")
        return [index] if isinstance(index, Node) else []
    return list(node.all_input_nodes)


def rebound_consumer_dims(
    node: Node,
) -> tuple[list[int | torch.SymInt], bool] | None:
    """The dims an operand of ``node`` is compared against, and whether the
    operands are placed as a PointwiseLowering places them
    (``operand_positions``).

    Only a PointwiseLowering expands a lower-rank operand by block id
    (``TileDispatch.broadcast_expand_dims``) and reads a higher-rank one, the
    input of a reduction over extent-1 dims, without the reduced dims
    (``size1_reduction_positions``).  ``tl.where``, the inline asm,
    ``hl.join``, the combine functions of a tuple reduce / scan and the
    matmul accumulator receive their operands unexpanded and so right-align
    them: a stack's or join's operands meet the result without the stacked
    (last) dim, a tuple reduce or scan's inputs meet each other, a
    tuple-result inline asm's operands meet its (broadcast) outputs.  A
    single-input reduce or scan has nothing to re-bind against.
    """
    value = node.meta.get("val")
    target = node.target
    if target is torch.ops.aten.stack.default or target is join:
        if not isinstance(value, torch.Tensor):
            return None
        sizes: list[int | torch.SymInt] = [*value.shape]
        if target is join:
            dim = value.ndim - 1
        else:
            dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
            assert isinstance(dim, int)
            dim %= value.ndim
        del sizes[dim]
        return sizes, False
    if target is _reduce or target is _associative_scan:
        is_tuple_input = (
            node.args[4] if len(node.args) > 4 else node.kwargs.get("is_tuple_input")
        )
        if not is_tuple_input:
            return None
        first = next(
            (
                operand.meta["val"]
                for operand in node.all_input_nodes
                if isinstance(operand.meta.get("val"), torch.Tensor)
            ),
            None,
        )
        return None if first is None else ([*first.shape], False)
    if target is inline_asm_elementwise:
        if isinstance(value, (list, tuple)):
            value = value[0] if value else None
        return ([*value.shape], False) if isinstance(value, torch.Tensor) else None
    if target is torch.ops.aten.gather.default:
        source = node.args[0] if node.args else None
        source_val = source.meta.get("val") if isinstance(source, Node) else None
        if not isinstance(source_val, torch.Tensor):
            return None
        return [*source_val.shape], False
    if not isinstance(value, torch.Tensor):
        return None
    if target in _MATMUL_WITH_ACCUMULATOR:
        return matmul_product_sizes(node), False
    if target is torch.ops.aten.where.self:
        return [*value.shape], False
    return [*value.shape], True


def matmul_product_sizes(node: Node) -> list[int | torch.SymInt]:
    """The dims of the product a matmul adds its accumulator to, read from its
    operands (``_dot_result_shape``: the broadcast batch, the lhs rows, the rhs
    columns): ``hl.dot``'s result takes the accumulator's sizes, so comparing
    the accumulator with the result would compare it with itself."""
    if node.target is hl_dot:
        lhs, rhs = node.args[0], node.args[1]
    else:
        lhs, rhs = node.args[1], node.args[2]
    assert isinstance(lhs, Node) and isinstance(rhs, Node)
    lhs_val, rhs_val = lhs.meta["val"], rhs.meta["val"]
    assert isinstance(lhs_val, torch.Tensor) and isinstance(rhs_val, torch.Tensor)
    return _dot_result_shape(lhs_val, rhs_val)


def rebound_block_dims(
    env: CompileEnvironment,
    config: Config | None,
    value: torch.Tensor,
    consumer_sizes: Sequence[int | torch.SymInt],
    consumer_block_ids: Sequence[int | None],
    *,
    pointwise_placement: bool,
) -> list[tuple[int, int, int]]:
    """Dims of ``value`` that a consumer binds to a different block id.

    ``consumer_sizes`` / ``consumer_block_ids`` describe the consumer's dims
    (the dims of a pointwise op's result, the tiles of a store subscript).
    Helion's tiles are positional arrays: an operand of the consumer's rank
    is right-aligned (``PointwiseLowering._check_block_broadcast_compatibility``)
    and a store or atomic value is right-aligned whatever its rank
    (the lowering passes it on unexpanded), so the consumer
    reads the element at the same *position*.  A pointwise operand of another
    rank is placed as a PointwiseLowering reads it (``pointwise_placement``).
    A lower-rank one is placed as ``TileDispatch.broadcast_expand_dims``
    places it: every source dim is matched to a result dim, a tile dim to the
    one with its canonical block id, a non-tile dim to an unused non-tile dim
    of equal size or else the last unused dim, and the source dims then
    occupy the matched positions *in order* (the expansion only inserts
    ``None``, it never permutes), so ``b[tile1, tile0]`` meets a
    ``[tile0, tile1, tile2]`` result positionally while ``b[tile1]`` is its
    middle-dim broadcast.  A higher-rank one is the input of a reduction over
    extent-1 dims, which inductor lowers element-wise; it meets the result
    without the reduced dims (``size1_reduction_positions``).

    The SIMT lowering keeps each thread's element by block-id coordinates, so
    a dim bound to another block id must be exchanged between threads (or the
    program refused).  Each such dim comes back as
    ``(value_dim, value_block_id, consumer_block_id)``.
    Dims that are not block ids (static extents; a reduction dim is a block
    id here, cute pads factory tensors so every slice gets one) or that
    broadcast (stride 0, or a block whose extent under ``config`` is 1, on
    either side) bind nothing; without a ``config`` every block may be wider
    than 1.  A dim bound to a block id already on another axis of the same
    tensor is rejected earlier (``check_repeated_block_ids``).
    """
    consumer_canonical = [
        None if block_id is None else env.canonical_block_id(block_id)
        for block_id in consumer_block_ids
    ]
    positions = operand_positions(
        env,
        value,
        consumer_sizes,
        consumer_block_ids,
        pointwise_placement=pointwise_placement,
    )
    rebound: list[tuple[int, int, int]] = []
    for dim, size in enumerate(value.shape):
        position = positions[dim]
        if position < 0 or value.stride(dim) == 0:
            continue
        block_id = env.get_block_id(size)
        if block_id is None or (
            config is not None and block_extent(env, config, block_id) == 1
        ):
            continue
        consumer_block_id = consumer_block_ids[position]
        if consumer_block_id is None or (
            config is not None and block_extent(env, config, consumer_block_id) == 1
        ):
            continue
        if env.canonical_block_id(block_id) != consumer_canonical[position]:
            rebound.append((dim, block_id, consumer_block_id))
    return rebound


def tensor_dim_block_ids(
    env: CompileEnvironment, sizes: Sequence[int | torch.SymInt]
) -> list[int | None]:
    """The block id each of ``sizes`` names, ``None`` for non-block extents."""
    return [
        env.get_block_id(size) if isinstance(size, torch.SymInt) else None
        for size in sizes
    ]


def fx_subscript_dims(
    tensor: torch.Tensor, index: Sequence[object]
) -> tuple[list[int | torch.SymInt], list[int | None]]:
    """The dims of ``tensor[index]`` and the block id of each tile dim, from
    the traced index alone (a slice's block is only resolved at codegen)."""
    env = CompileEnvironment.current()
    sizes: list[int | torch.SymInt] = []
    block_ids: list[int | None] = []
    tensor_dim = 0
    for idx in index:
        if idx is None:
            sizes.append(1)
            block_ids.append(None)
            continue
        if isinstance(idx, torch.SymInt):
            # A scalar index, of a block or not, is no dim of the value
            # (``block_scalar_origin``).
            if is_block_size_index(idx):
                sizes.append(idx)
                block_ids.append(env.get_block_id(idx))
        elif isinstance(idx, torch.Tensor):
            sizes.extend(idx.shape)
            block_ids.extend(tensor_dim_block_ids(env, idx.shape))
        elif isinstance(idx, slice) and tensor_dim < tensor.ndim:
            sizes.append(compute_slice_size(idx, tensor.shape[tensor_dim]))
            block_ids.append(None)
        tensor_dim += 1
    return sizes, block_ids


def renamed_tile_dims(
    env: CompileEnvironment, node: Node, config: Config | None = None
) -> list[tuple[int, int, int]]:
    """Dims of a view's input that become another tile's dim in its result.

    With 128 x 128 tiles, s = torch.sum(y, 1) is one value per row. These
    views give it the shape of one value per column:

        s.view(1, y.size(1))      # [tile_m] -> [1, tile_n]
        s[None, :].expand_as(y)   # [1, tile_m] -> [tile_m, tile_n]

    Each such dim comes back as ``(dim, its block id, the result's block
    id)``. A dim that broadcasts (stride 0, or a tile of one element under
    ``config``) renames nothing, and neither does a view of a constant or a
    view that merges or splits dims, such as tile_n columns in groups of 32.
    """
    if node.target not in _VIEWS:
        return []
    base = node
    while base.target in _VIEWS and isinstance(base.args[0], Node):
        base = base.args[0]
    if base.target in _FILLS:
        return []
    source = node.args[0].meta.get("val") if isinstance(node.args[0], Node) else None
    result = node.meta.get("val")
    if not isinstance(source, torch.Tensor) or not isinstance(result, torch.Tensor):
        return []
    if node.target is torch.ops.aten.expand.default:
        # Placed like an operand of y: s.expand_as(y) stays on y's rows.
        return rebound_block_dims(
            env,
            config,
            source,
            result.shape,
            tensor_dim_block_ids(env, result.shape),
            pointwise_placement=True,
        )
    if node.target not in VIEW_TARGETS:
        return []
    # Added and removed unit dims do not move the others.
    dims = [
        dim for dim, size in enumerate(source.shape) if not env.known_equal(size, 1)
    ]
    sizes = [size for size in result.shape if not env.known_equal(size, 1)]
    if len(dims) != len(sizes):
        return []
    renamed = []
    for dim, size in zip(dims, sizes, strict=True):
        block_id = env.get_block_id(source.shape[dim])
        new_id = env.get_block_id(size)
        # A rename only changes which thread owns each element. For
        # [tm, 2, 4] -> [tn, 4, 2] the two trailing coordinates also
        # change, even with tm == tn. Leave the whole view to reshape.
        if block_id is None or new_id is None:
            if not env.known_equal(source.shape[dim], size):
                return []
            continue
        if env.canonical_block_id(block_id) == env.canonical_block_id(new_id):
            continue
        if config is not None:
            extents = [block_extent(env, config, block) for block in (block_id, new_id)]
            if extents[0] is None or extents[0] != extents[1]:
                return []
            if extents[0] == 1:
                continue
        if source.stride(dim) == 0:
            continue
        renamed.append((dim, block_id, new_id))
    return renamed


def node_may_rebind_block_ids(env: CompileEnvironment, node: Node) -> bool:
    """Whether ``node`` may bind an operand dim to another block id (an
    exchange, ``rebound_block_dims``), whatever the config: a pointwise op or
    one of ``REBOUND_CHECK_TARGETS`` against its operands, a store or atomic
    against its value, a load or store against its mask, a view against its
    input (``renamed_tile_dims``)."""

    def rebinds(
        value: object,
        sizes: Sequence[int | torch.SymInt],
        block_ids: Sequence[int | None],
        pointwise_placement: bool,
    ) -> bool:
        return (
            isinstance(value, torch.Tensor)
            and value.ndim > 0
            and bool(
                rebound_block_dims(
                    env,
                    None,
                    value,
                    sizes,
                    block_ids,
                    pointwise_placement=pointwise_placement,
                )
            )
        )

    if node.op != "call_function":
        return False
    target = node.target
    args = map_arg(node.args, lambda arg: arg.meta.get("val"))
    if target is load or target is store or target in ATOMIC_OPS:
        tensor, index = args[0], args[1]
        if not isinstance(tensor, torch.Tensor) or not isinstance(index, (list, tuple)):
            return False
        sizes, block_ids = fx_subscript_dims(tensor, index)
        checked = (args[2],) if target is load else args[2:4]
        return any(rebinds(arg, sizes, block_ids, False) for arg in checked)
    if renamed_tile_dims(env, node):
        return True
    if not (
        target in REBOUND_CHECK_TARGETS
        or (
            isinstance(target, torch._ops.OpOverload)
            and torch.Tag.pointwise in target.tags
        )
    ):
        return False
    consumer = rebound_consumer_dims(node)
    if consumer is None or not consumer[0]:
        return False
    sizes, pointwise_placement = consumer
    block_ids = tensor_dim_block_ids(env, sizes)
    if target is torch.ops.aten.gather.default:
        gather_dim = node.args[1] if len(node.args) > 1 else node.kwargs["dim"]
        assert isinstance(gather_dim, int)
        block_ids[gather_dim % len(block_ids)] = None
    return any(
        rebinds(operand.meta.get("val"), sizes, block_ids, pointwise_placement)
        for operand in rebound_operands(node)
    )
