"""Epilogue subtiling: split → pointwise → multi-store/atomic pattern.

Splits the epilogue along a tile dimension by a power-of-two factor S.

    Before:
        acc = matmul(...)                    # [M, N] in TMEM
        v = pointwise(acc)                   # e.g. bias add, cast
        store(v, [tile_m, tile_n])

    After (S=2):
        acc = matmul(...)                    # [M, N]
        view -> [S, M, N//S]                # reshape to expose split factor
        piece_0, piece_1 = tl.split(...)    # split into S pieces

        v_0 = pointwise(piece_0)            # [M, N//S] -- cloned per piece
        v_1 = pointwise(piece_1)

        store(v_0, [tile_m, tile_n + 0])    # store/atomic each piece separately
        store(v_1, [tile_m, tile_n + N//S])
"""

from __future__ import annotations

import math
import operator
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import torch
from torch.fx import map_arg

from ..autotuner.config_fragment import integer_power_of_two
from ..language._tracing_ops import _phi
from ..language.view_ops import split as hl_split
from .compile_environment import CompileEnvironment
from .compile_environment import FixedBlockSizeSource
from .compile_environment import LoopSpecBlockSizeSource
from .host_function import HostFunction
from .indexing_strategy import is_block_size_index
from .indexing_strategy import is_scalar_subscript
from .indexing_strategy import subscript_tile_info
from .indexing_strategy import subscript_value_dims
from .inductor_lowering import APIFuncLowering

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator

CUTE_DIM_LOCAL_COORD_META = "cute_dim_local_coords"
_PYTHON_POINTWISE_TARGETS = frozenset(
    {
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.neg,
    }
)


class EpilogueSubtilingCandidate(NamedTuple):
    output_node: torch.fx.Node
    pointwise_nodes: list[torch.fx.Node]
    boundary: torch.fx.Node
    split_dim: int
    block_id: int | None
    split_size: int | torch.SymInt
    # Output subscript position that receives the per-piece offset.  This can
    # differ from split_dim (a boundary dim) when the epilogue changes dimension
    # order or an integer output subscript removes a value dimension.
    output_split_dim: int


def apply_epilogue_subtiling(
    graph: torch.fx.Graph,
    split_factor: int,
    configured_block_sizes: dict[int, int | torch.SymInt],
    descriptor_output_nodes: set[torch.fx.Node],
    configured_extents: dict[int, int | None],
    rolled: set[int],
) -> bool:
    """Apply epilogue subtiling to the graph in-place.

    ``configured_extents`` gives each configured tile's extent under the
    config, or None where it stays dynamic
    (``CompileEnvironment.config_value``): it settles which tiles the split
    may take (``_find_split_candidate``).
    """
    if split_factor < 2 or not integer_power_of_two(split_factor):
        raise ValueError(
            f"epilogue_subtile expects a power-of-two >= 2, got {split_factor}"
        )
    env = CompileEnvironment.current()
    changed = False

    for candidate in _iter_eligible_epilogue_chains(
        graph,
        env,
        split_factor,
        descriptor_output_nodes,
        configured_extents,
        rolled=rolled,
    ):
        _rewrite_chain(
            graph,
            env,
            candidate,
            split_factor,
            configured_block_sizes,
        )
        changed = True

    if changed:
        # Keep writes through aliases until DeviceIR separates the bindings.
        from .device_ir import eliminate_dead_code

        eliminate_dead_code(graph)
    return changed


def has_epilogue_subtiling_candidate(
    graphs: Iterable[torch.fx.Graph], split_factor: int = 2
) -> bool:
    """Return whether any of ``graphs`` has an eligible epilogue chain.

    Without a config, the extent a tile has under every config decides where
    there is one: a literal block size, 1 for a dim of size 1
    (``LoopSpecBlockSizeSource``), or None for a tile no config fixes
    (``block_size=k`` over a dynamic ``k``), which is never split
    (``_find_split_candidate``).  The tracing hint decides a tile some config
    may resize.  Under a config that subtiles, the stores take tensor
    descriptors (``ConfigSpec.fix_epilogue_subtile_store_indexing``), which
    can split a full slice only at a static power-of-two extent.
    Testing divisibility here must not guard an input size.
    """
    from ..language.memory_ops import store

    if not (integer_power_of_two(split_factor) and split_factor >= 2):
        return False
    env = CompileEnvironment.current()
    known_extents: dict[int, int | None] = {}
    for info in env.block_sizes:
        if not info.is_tile:
            continue
        source = info.block_size_source
        if isinstance(source, FixedBlockSizeSource):
            if isinstance(source.value, int):
                known_extents[info.block_id] = source.value
            elif not env.config_may_fix(source.value):
                known_extents[info.block_id] = None
        elif (
            isinstance(source, LoopSpecBlockSizeSource)
            and isinstance(info.size, (int, torch.SymInt))
            and env.known_equal(info.size, 1)
        ):
            known_extents[info.block_id] = 1
    return any(
        True
        for graph in graphs
        for _ in _iter_eligible_epilogue_chains(
            graph,
            env,
            split_factor,
            {node for node in graph.nodes if node.target is store},
            known_extents,
            slice_divides=lambda size: env.size_hint(size) % split_factor == 0,
        )
    )


def _iter_eligible_epilogue_chains(
    graph: torch.fx.Graph,
    env: CompileEnvironment,
    split_factor: int,
    descriptor_output_nodes: set[torch.fx.Node] | None = None,
    configured_extents: dict[int, int | None] | None = None,
    slice_divides: Callable[[int | torch.SymInt], bool] | None = None,
    rolled: set[int] | None = None,
) -> Iterator[EpilogueSubtilingCandidate]:
    """Yield eligible store/atomic + pointwise chains that can be split.

    ``slice_divides`` tests whether the factor divides a full slice's extent
    (by default exactly, which guards a symbolic extent).
    """
    from ..language.atomic_ops import atomic_add
    from ..language.atomic_ops import atomic_extra_mask
    from ..language.memory_ops import store

    descriptor_output_nodes = descriptor_output_nodes or set()
    configured_extents = configured_extents or {}
    for output_node in list(graph.nodes):
        if output_node.op != "call_function" or output_node.target not in (
            store,
            atomic_add,
        ):
            continue
        if output_node.target is atomic_add and (
            output_node.users or atomic_extra_mask(output_node.args) is not None
        ):
            # A piece would take the whole tile's mask.
            continue
        if output_node.target is atomic_add and not env.backend.uses_triton_compiler:
            continue

        if (
            output_node.target is store
            and (
                output_node.args[3]
                if len(output_node.args) > 3
                else output_node.kwargs.get("extra_mask")
            )
            is not None
        ):
            # The mask belongs to the original store, not to a piece.
            continue
        value_node = output_node.args[2]
        if not isinstance(value_node, torch.fx.Node) or not isinstance(
            value_node.meta.get("val"), torch.Tensor
        ):
            continue

        value = value_node.meta["val"]
        index = output_node.args[1]
        if not isinstance(index, (list, tuple)):
            continue
        value_dims = subscript_value_dims(index)
        if sum(map(len, value_dims)) != value.ndim:
            # A lower-rank store broadcasts from the right. A piece
            # does not have the descriptor's full value rank.
            continue
        chain = trace_pointwise_chain(value_node)
        if chain is None:
            continue

        boundary, pointwise_nodes = chain
        if _split_crosses_write(boundary, pointwise_nodes, output_node):
            continue
        boundary_val = boundary.meta.get("val")
        if not isinstance(boundary_val, torch.Tensor):
            continue

        # Tensor descriptors require the value tile shape to match the descriptor
        # block shape.  For outputs like out[tile_m, :], split the static slice
        # dimension first instead of the tiled row dimension.
        static_slice_candidate = (
            _find_static_slice_split_candidate(
                value,
                output_node,
                value_dims,
                slice_divides or (lambda size: bool(size % split_factor == 0)),
            )
            if output_node in descriptor_output_nodes
            else None
        )
        if static_slice_candidate is not None:
            value_dim, output_split_dim, split_size = static_slice_candidate
            if _slice_behind_scalar_entry(output_node, output_split_dim):
                continue
            # The output slice names an axis of the stored value. A
            # reduction or permute can move it along the chain.
            size = value.size(value_dim)
            extent = env.static_kernel_tensor_extent(size)
            # A padded factory can have a literal width of 64 for a
            # destination of 48. Pieces of 32 at offsets 0 and 24
            # would overlap, including for atomic adds.
            if (
                not integer_power_of_two(extent)
                or env.static_kernel_tensor_extent(split_size) != extent
            ):
                continue
            slice_id = env.get_block_id(size)
            if slice_id is not None and (
                not env.block_sizes[slice_id].reduction
                or (rolled is not None and slice_id in rolled)
            ):
                continue
            axis = _slice_input_dim(env, boundary, pointwise_nodes, slice_id, value_dim)
            if axis is None:
                continue
            split_dim = axis
            block_id = None
        else:
            split_candidate = _find_split_candidate(
                boundary_val,
                env,
                split_factor,
                configured_extents,
            )
            if split_candidate is None:
                continue
            split_dim, block_id, split_size = split_candidate
            if not _chain_keeps_split_block(env, boundary, pointwise_nodes, block_id):
                continue
            output_split_dim = _find_output_split_dim(env, output_node, block_id)
            if output_split_dim is None:
                continue
            # A transpose moves the pieces too. They must land on
            # exactly the axis the store offsets.
            if (
                tuple(_block_dims(env, value_node, block_id))
                != value_dims[output_split_dim]
            ):
                continue
        yield EpilogueSubtilingCandidate(
            output_node=output_node,
            pointwise_nodes=pointwise_nodes,
            boundary=boundary,
            split_dim=split_dim,
            block_id=block_id,
            split_size=split_size,
            output_split_dim=output_split_dim,
        )


def _find_output_split_dim(
    env: CompileEnvironment,
    output_node: torch.fx.Node,
    block_id: int,
) -> int | None:
    """Find the single output subscript position indexed by ``block_id``.

    Returns None if the tile is not indexed directly at exactly one position, or
    if it also feeds a tensor indexer (e.g. ``idx[tile_m]``), which would not be
    split along with the stored value.  None as well when an entry is a scalar
    of the block (``tile.begin``, ``tile.id``, ``tile.end``, a grid index):
    ``subscript_tile_info`` names the block of the tile and of its scalars
    alike, and a scalar is one element of the target, which the pieces of the
    stored value do not divide.  Also None when the store reads the
    tile's index off the size of a value from outside its loop (``sym_size``
    of a loop input, such as a row total carried into an inner loop): that
    index lowers to the size itself, not an expression the pieces' indices
    (``_new_subtile_index_node``) can offset.
    """
    subscript_arg = output_node.args[1]
    if not isinstance(subscript_arg, (list, tuple)):
        return None
    positions = []
    for i, subscript in enumerate(subscript_arg):
        if not isinstance(subscript, torch.fx.Node):
            continue
        if (info := subscript_tile_info(env, subscript)) is not None:
            if info.block_id == block_id:
                if "tile_with_offset" not in subscript.meta and not (
                    is_block_size_index(subscript.meta.get("val"))
                ):
                    return None
                positions.append(i)
            continue
        val = subscript.meta.get("val")
        if isinstance(val, torch.Tensor) and any(
            env.get_block_id(size) == block_id for size in val.shape
        ):
            return None
    if len(positions) != 1:
        return None
    (position,) = positions
    index = cast("torch.fx.Node", subscript_arg[position])
    if index.target is torch.ops.aten.sym_size.int:
        return None
    return position


def _rewrite_chain(
    graph: torch.fx.Graph,
    env: CompileEnvironment,
    candidate: EpilogueSubtilingCandidate,
    split_factor: int,
    configured_block_sizes: dict[int, int | torch.SymInt],
) -> None:
    boundary = candidate.boundary
    block_id = candidate.block_id
    split_dim = candidate.split_dim
    boundary_val = boundary.meta["val"]
    # The descriptor needs concrete offsets. Piece metadata has to use
    # the very same symbolic extent as _reshape_and_split: the piece can
    # meet a second read of the boundary in a later op.
    piece_shape_size = boundary_val.size(split_dim) // split_factor
    shape_block = env.get_block_id(boundary_val.size(split_dim))
    piece_block_size = (
        configured_block_sizes.get(block_id, boundary_val.size(split_dim))
        // split_factor
        if block_id is not None
        else env.size_hint(candidate.split_size // split_factor)
    )

    with graph.inserting_before(candidate.pointwise_nodes[0]):
        pieces = _reshape_and_split(graph, boundary, split_dim, split_factor, block_id)

    # Clone pointwise ops for each piece and split broadcasted inputs as needed.
    node_pieces: dict[torch.fx.Node, list[torch.fx.Node]] = {boundary: pieces}
    with graph.inserting_before(candidate.output_node):
        for pw in candidate.pointwise_nodes:
            # Static-slice splits only split the main value chain.  There is no
            # tile block id to use for splitting other broadcasted inputs.
            if block_id is not None:
                for arg_node in _tensor_input_nodes(pw):
                    if arg_node in node_pieces:
                        continue
                    if split_nodes := _split_node_for_block(
                        graph,
                        env,
                        arg_node,
                        block_id,
                        split_factor,
                    ):
                        node_pieces[arg_node] = split_nodes

            node_pieces[pw] = [
                _clone_pointwise_piece(
                    graph,
                    env,
                    pw,
                    piece_idx,
                    node_pieces,
                    piece_shape_size,
                    shape_block,
                    split_dim,
                )
                for piece_idx in range(split_factor)
            ]

    pw_results = node_pieces[candidate.pointwise_nodes[-1]]

    _rewrite_output_node(
        graph,
        candidate.output_node,
        pw_results,
        candidate.output_split_dim,
        piece_shape_size,
        piece_block_size,
        block_id,
    )


def _tensor_input_nodes(node: torch.fx.Node) -> list[torch.fx.Node]:
    return [
        n for n in node.all_input_nodes if isinstance(n.meta.get("val"), torch.Tensor)
    ]


def _clone_pointwise_piece(
    graph: torch.fx.Graph,
    env: CompileEnvironment,
    pointwise_node: torch.fx.Node,
    piece_idx: int,
    node_pieces: dict[torch.fx.Node, list[torch.fx.Node]],
    piece_shape_size: int | torch.SymInt,
    block_id: int | None,
    split_dim: int,
) -> torch.fx.Node:
    def _remap(arg: torch.fx.Node) -> torch.fx.Node:
        split_nodes = node_pieces.get(arg)
        return arg if split_nodes is None else split_nodes[piece_idx]

    cloned = graph.call_function(
        cast("Callable[..., object]", pointwise_node.target),
        map_arg(pointwise_node.args, _remap),
        map_arg(pointwise_node.kwargs, _remap),
    )
    orig_val = pointwise_node.meta.get("val")
    if isinstance(orig_val, torch.Tensor):
        cloned.meta = {
            **pointwise_node.meta,
            "val": orig_val.new_empty(
                [
                    piece_shape_size
                    if (
                        dim == split_dim
                        if block_id is None
                        else env.get_block_id(size) == block_id
                    )
                    else size
                    for dim, size in enumerate(orig_val.shape)
                ]
            ),
        }
    else:
        cloned.meta = {**pointwise_node.meta, "val": orig_val}
    return cloned


def _split_node_for_block(
    graph: torch.fx.Graph,
    env: CompileEnvironment,
    node: torch.fx.Node,
    block_id: int,
    split_factor: int,
) -> list[torch.fx.Node] | None:
    """Split a node along the dim matching block_id, or return None."""
    node_val = node.meta.get("val")
    if not isinstance(node_val, torch.Tensor):
        return None

    split_dim = _find_split_dim_for_block(node_val, env, block_id, split_factor)
    if split_dim is None:
        return None

    return _reshape_and_split(graph, node, split_dim, split_factor, block_id)


def _rewrite_output_node(
    graph: torch.fx.Graph,
    output_node: torch.fx.Node,
    pieces: list[torch.fx.Node],
    output_dim: int,
    piece_shape_size: int | torch.SymInt,
    piece_block_size: int | torch.SymInt,
    block_id: int | None,
) -> None:
    subscript_arg = output_node.args[1]
    assert isinstance(subscript_arg, (list, tuple))
    subscript = list(cast("list[object] | tuple[object, ...]", subscript_arg))
    group_id = output_node.name

    with graph.inserting_before(output_node):
        for piece_idx, piece in enumerate(pieces):
            new_subscript = [*subscript]
            if block_id is None:
                # Static-slice split: rewrite ":" into concrete slice ranges.
                offset = piece_idx * piece_block_size
                new_subscript[output_dim] = slice(offset, offset + piece_block_size)
            else:
                base_index_node = subscript[output_dim]
                assert isinstance(base_index_node, torch.fx.Node)
                new_subscript[output_dim] = _new_subtile_index_node(
                    graph,
                    base_index_node,
                    piece_idx,
                    piece_shape_size,
                    piece_block_size,
                    block_id,
                )
            new_args = (
                output_node.args[0],
                new_subscript,
                piece,
                *output_node.args[3:],
            )
            new_output = graph.call_function(
                cast("Callable[..., object]", output_node.target),
                # pyrefly: ignore [bad-argument-type]
                new_args,
                output_node.kwargs,
            )
            new_output.meta = {
                **output_node.meta,
                # Split pieces still represent one logical store/atomic.  The
                # codegen path uses this group id to reuse the original indexing
                # strategy slot across all pieces.
                "epilogue_subtile_group_id": group_id,
                "epilogue_subtile_primary_output": piece_idx == 0,
            }

    graph.erase_node(output_node)


def _new_subtile_index_node(
    graph: torch.fx.Graph,
    base_index_node: torch.fx.Node,
    piece_idx: int,
    piece_shape_size: int | torch.SymInt,
    piece_block_size: int | torch.SymInt,
    block_id: int,
) -> torch.fx.Node:
    from .aten_lowering import alias_lowering

    piece_offset = piece_idx * piece_shape_size
    # The piece starts at its offset within the tile, past any offset the
    # store adds to the tile's index (``tile.index + k``).
    base = subscript_tile_info(CompileEnvironment.current(), base_index_node)
    node = graph.call_function(operator.add, (base_index_node, 0))
    node.meta = {
        **base_index_node.meta,
        # This node adds zero to one runtime input. Its source's cached
        # lowering can require additional runtime offset inputs.
        "lowering": alias_lowering,
        "val": base_index_node.meta["val"] + piece_offset,
        "tile_with_offset": {
            "block_id": block_id,
            "offset": (0 if base is None else base.offset) + piece_offset,
            "block_size": piece_block_size,
            "mask_offset": piece_offset,
        },
    }
    return node


def _reshape_and_split(
    graph: torch.fx.Graph,
    node: torch.fx.Node,
    split_dim: int,
    split_factor: int,
    block_id: int | None,
) -> list[torch.fx.Node]:
    """Reshape [... N ...] -> [... S, N//S ...] at split_dim and recursively split."""
    val = node.meta["val"]
    piece_size = val.size(split_dim) // split_factor
    reshape_shape = list(val.shape)
    reshape_shape[split_dim] = split_factor
    reshape_shape.insert(split_dim + 1, piece_size)
    reshaped_val = val.reshape(reshape_shape)
    # The split only reads its operand. Replaying the operand's in-place
    # update on a reshape would write that shape back to the original aliases.
    base_meta = node.meta.copy()
    base_meta.pop("augmented_assignment", None)
    base_meta.pop("lowered_from_inplace", None)
    reshape_node = _new_node(
        graph,
        torch.ops.aten.view.default,
        (node, reshape_shape),
        base_meta,
        reshaped_val,
    )
    if block_id is not None:
        _set_dim_coord_meta(
            reshape_node,
            _initial_subtile_dim_coord_meta(
                node,
                split_dim,
                split_factor,
                piece_size,
                block_id,
            ),
        )
    return _recursive_split(
        graph,
        reshape_node,
        reshaped_val,
        split_dim,
        split_factor,
        base_meta,
    )


def _split_dim_2(
    graph: torch.fx.Graph,
    node: torch.fx.Node,
    val: torch.Tensor,
    dim: int,
    base_meta: dict[str, object],
) -> list[torch.fx.Node]:
    """Split a tensor along ``dim`` (which must have size 2) using hl.split."""
    ndim = len(val.shape)
    # hl.split requires the split dim to be last
    if dim != ndim - 1:
        perm = [i for i in range(ndim) if i != dim] + [dim]
        input_node = node
        val = val.permute(perm)
        node = _new_node(
            graph,
            torch.ops.aten.permute.default,
            (node, perm),
            base_meta,
            val,
        )
        _set_dim_coord_meta(node, _permute_dim_coord_meta(input_node, perm))

    out_shape = val.shape[:-1]
    half_vals = [val.new_empty(out_shape) for _ in range(2)]
    split_node = graph.call_function(hl_split, (node,))
    split_node.meta = {
        **base_meta,
        "val": tuple(half_vals),
        "lowering": APIFuncLowering(hl_split),
    }

    halves = []
    for i in range(2):
        gi = graph.call_function(operator.getitem, (split_node, i))
        gi.meta = {**base_meta, "val": half_vals[i]}
        _set_dim_coord_meta(gi, _drop_last_dim_coord_meta(node))
        _set_lowering(gi)
        halves.append(gi)
    return halves


def _recursive_split(
    graph: torch.fx.Graph,
    node: torch.fx.Node,
    val: torch.Tensor,
    dim: int,
    factor: int,
    base_meta: dict[str, object],
) -> list[torch.fx.Node]:
    """Recursively split along ``dim`` into ``factor`` pieces via tl.split."""
    if factor == 1:
        return [node]

    if factor == 2:
        return _split_dim_2(graph, node, val, dim, base_meta)

    # factor > 2: reshape [S] → [2, S//2] at dim, split the 2,
    # then recursively split each half's [S//2].
    new_shape = list(val.shape)
    new_shape[dim] = 2
    new_shape.insert(dim + 1, factor // 2)
    reshaped_val = val.reshape(new_shape)
    reshaped = _new_node(
        graph,
        torch.ops.aten.view.default,
        (node, new_shape),
        base_meta,
        reshaped_val,
    )
    _set_dim_coord_meta(
        reshaped,
        _reshape_split_factor_dim_coord_meta(node, dim, factor),
    )

    halves = _split_dim_2(graph, reshaped, reshaped_val, dim, base_meta)
    result: list[torch.fx.Node] = []
    for h in halves:
        result.extend(
            _recursive_split(
                graph,
                h,
                h.meta["val"],
                dim,
                factor // 2,
                base_meta,
            )
        )
    return result


def _get_dim_coord_meta(node: torch.fx.Node) -> list[object | None]:
    meta = node.meta.get(CUTE_DIM_LOCAL_COORD_META)
    if isinstance(meta, (list, tuple)):
        return [*meta]
    val = node.meta.get("val")
    return [None] * val.dim() if isinstance(val, torch.Tensor) else []


def _set_dim_coord_meta(
    node: torch.fx.Node,
    meta: list[object | None] | None,
) -> None:
    if meta is not None and any(item is not None for item in meta):
        node.meta[CUTE_DIM_LOCAL_COORD_META] = meta


def _initial_subtile_dim_coord_meta(
    node: torch.fx.Node,
    split_dim: int,
    split_factor: int,
    piece_size: int | torch.SymInt,
    block_id: int,
) -> list[object | None]:
    meta = _get_dim_coord_meta(node)
    return [
        *meta[:split_dim],
        {
            "block_id": block_id,
            "divisor": piece_size,
            "modulus": split_factor,
        },
        {
            "block_id": block_id,
            "divisor": 1,
            "modulus": piece_size,
        },
        *meta[split_dim + 1 :],
    ]


def _permute_dim_coord_meta(
    node: torch.fx.Node,
    perm: list[int],
) -> list[object | None] | None:
    meta = _get_dim_coord_meta(node)
    if not meta:
        return None
    return [meta[i] if i < len(meta) else None for i in perm]


def _drop_last_dim_coord_meta(node: torch.fx.Node) -> list[object | None] | None:
    meta = _get_dim_coord_meta(node)
    if not meta:
        return None
    return meta[:-1]


def _reshape_split_factor_dim_coord_meta(
    node: torch.fx.Node,
    dim: int,
    factor: int,
) -> list[object | None] | None:
    meta = _get_dim_coord_meta(node)
    if dim >= len(meta):
        return None
    old = meta[dim]
    if not isinstance(old, dict) or not isinstance(old.get("block_id"), int):
        return None
    divisor = old.get("divisor", 1)
    return [
        *meta[:dim],
        {
            "block_id": old["block_id"],
            "divisor": divisor * (factor // 2),
            "modulus": 2,
        },
        {
            "block_id": old["block_id"],
            "divisor": divisor,
            "modulus": factor // 2,
        },
        *meta[dim + 1 :],
    ]


def _split_crosses_write(
    boundary: torch.fx.Node, chain: list[torch.fx.Node], output: torch.fx.Node
) -> bool:
    """Check the whole interval in which splitting can move a read.

    The boundary is split before the first operation. All remaining
    operands are read at the store. Both sets of pieces are reused, so
    two reads of an alias on opposite sides of a write could collapse
    to either the old or the new value.
    """
    state = HostFunction.current().compiler_state
    if not state.updates_in_place:
        return False
    from .device_ir import _in_place_update

    # Follow the receivers of previous updates and both sides of merges.
    writes: dict[torch.UntypedStorage, list[torch.fx.Node]] = {}
    other = chain[0]
    while other is not output:
        if (other.target is _phi or _in_place_update(other)) and isinstance(
            result := other.meta.get("val"), torch.Tensor
        ):
            for storage in state.ssa_storages(result, through_updates=True):
                writes.setdefault(storage, []).append(other)
        other = other.next
    if not writes:
        return False

    # A view takes its value when it is consumed. Even an in-place
    # result with a single consumer can have another writer through a
    # saved view. Exclude the producer and consumer themselves: a private
    # update moves with the chain in the same order in every piece.
    internal = set(chain)
    read = output
    for node in reversed(chain):
        if _in_place_update(node) and isinstance(
            value := node.meta.get("val"), torch.Tensor
        ):
            if any(
                node < write < read
                for storage in state.ssa_storages(value, through_updates=True)
                for write in writes.get(storage, ())
            ):
                return True
        if not (isinstance(node.target, torch._ops.OpOverload) and node.target.is_view):
            read = node
        for arg in _tensor_input_nodes(node):
            if arg in internal:
                continue
            for storage in state.ssa_storages(arg.meta["val"], through_updates=True):
                if not (changes := writes.get(storage)):
                    continue
                if arg is boundary:
                    if changes[0] < read:
                        return True
                elif read < changes[-1]:
                    return True
    return False


def trace_pointwise_chain(
    value_node: torch.fx.Node,
) -> tuple[torch.fx.Node, list[torch.fx.Node]] | None:
    """Return the tensor-producing boundary and pointwise nodes feeding a store.

    The boundary is the value ahead of the chain, which a split takes apart.
    None when the op at the head of the chain has no tensor argument (a
    factory such as ``aten.full``, or a mean or a variance, which lower into
    several buffers and read their operand through ``_extra_args``): there
    is no value ahead of such a chain.
    """
    pointwise_nodes: list[torch.fx.Node] = []
    current: torch.fx.Node | None = value_node
    while (
        isinstance(current, torch.fx.Node)
        and current.op == "call_function"
        and (
            isinstance(current.target, torch._ops.OpOverload)
            or current.target in _PYTHON_POINTWISE_TARGETS
        )
        and len(current.users) == 1
    ):
        pointwise_nodes.append(current)
        current = next(
            (
                arg
                for arg in current.args
                if isinstance(arg, torch.fx.Node)
                and isinstance(arg.meta.get("val"), torch.Tensor)
            ),
            None,
        )

    if not pointwise_nodes or not isinstance(current, torch.fx.Node):
        return None

    pointwise_nodes.reverse()
    return current, pointwise_nodes


def _find_split_candidate(
    value: torch.Tensor,
    env: CompileEnvironment,
    split_factor: int,
    configured_extents: dict[int, int | None],
) -> tuple[int, int, int | torch.SymInt] | None:
    """Find the tile dim to split: the innermost dim of ``value`` that is a
    tile, not a reduction dim or a jagged tile, or None.

    The factor must divide the extent the config gives that tile
    (``configured_extents``, from ``config_value``), whatever its tracing
    hint: a tile narrower than the factor would split into zero-width pieces
    that store nothing, and an extent the config leaves dynamic is never
    split; either keeps the store whole rather than splitting an outer tile
    dim.  The tracing hint decides a tile without an entry
    (``has_epilogue_subtiling_candidate``, for a tile some config may
    resize).
    """
    for dim in range(value.dim() - 1, -1, -1):
        size = value.size(dim)
        block_id = env.get_block_id(size)
        if (
            block_id is None
            or not env.block_sizes[block_id].is_tile
            or env.is_jagged_tile(block_id)
        ):
            continue
        if block_id in configured_extents:
            extent = configured_extents[block_id]
            if extent is None or extent % split_factor != 0:
                return None
        elif size % split_factor != 0:
            continue
        return dim, block_id, size
    return None


def _slice_behind_scalar_entry(output_node: torch.fx.Node, output_dim: int) -> bool:
    """Whether a scalar entry of the store's subscript, an FX node, stands
    ahead of position ``output_dim``.

    Keep these stores whole as before. Mapping the value dims now
    accounts for scalar entries, but a split would also have to support
    the resulting descriptor offsets.
    """
    subscript = output_node.args[1]
    assert isinstance(subscript, (list, tuple))
    return any(
        isinstance(entry, torch.fx.Node) and is_scalar_subscript(entry)
        for entry in subscript[:output_dim]
    )


def _find_static_slice_split_candidate(
    value: torch.Tensor,
    output_node: torch.fx.Node,
    value_dims: list[tuple[int, ...]],
    divides: Callable[[int | torch.SymInt], bool],
) -> tuple[int, int, int | torch.SymInt] | None:
    """Return value dim, subscript position, and size of a full-slice split
    whose extents ``divides`` accepts."""
    subscript_arg = output_node.args[1]
    if not isinstance(subscript_arg, (list, tuple)):
        return None

    target_arg = output_node.args[0]
    target_val = (
        target_arg.meta.get("val") if isinstance(target_arg, torch.fx.Node) else None
    )
    tensor_dim = 0
    candidate: tuple[int, int, int | torch.SymInt] | None = None
    # Iterate in output-subscript order to keep tensor/value dims aligned, but
    # keep the last eligible slice so we still prefer the innermost split dim.
    for output_dim, subscript in enumerate(subscript_arg):
        if subscript is None:
            continue
        if not isinstance(subscript, slice):
            tensor_dim += 1
            continue
        (value_dim,) = value_dims[output_dim]

        # Use the target tensor dimension for descriptor block shape.  The value
        # meta can be larger for full slices backed by reduction dimensions.
        split_size = (
            target_val.size(tensor_dim)
            if isinstance(target_val, torch.Tensor)
            else value.size(value_dim)
        )
        if (
            subscript.start is None
            and subscript.stop is None
            and subscript.step in (None, 1)
            and divides(value.size(value_dim))
            and divides(split_size)
        ):
            candidate = (value_dim, output_dim, split_size)
        tensor_dim += 1

    return candidate


def _chain_keeps_split_block(
    env: CompileEnvironment,
    boundary: torch.fx.Node,
    pointwise_nodes: list[torch.fx.Node],
    block_id: int,
) -> bool:
    """Whether no op of the chain gives up a dim of the split tile.

    A tile split halves the head of the chain and every other operand along
    the block (``_split_node_for_block``) and gives each node of the chain
    the halves (``_clone_pointwise_piece``).  A reduction of a dim of the
    block would reduce each half alone: ``x[tile_m, tile_n].sum(1,
    keepdim=True) - x[tile_m, tile_n]`` split along ``tile_n`` subtracts
    each half from the sum of that half.  A reduction of another dim acts
    on each half as it acts on the whole.  A view that folds a dim of the
    block into another (``tile.reshape(-1)``) would be asked, with the size
    it was traced with, for the elements of the whole tile.

    Such an op's result has fewer dims of the block than its operand, the
    value ahead of it in the chain: a reduction's has the operand's dims
    without the reduced ones (``keepdim`` leaves them as 1), and a folded
    dim has a product for its size. An elementwise op keeps them.
    Views must also keep the same runs of elements, and an indexing
    operation must not reach outside its piece.
    """
    previous = boundary
    for node in pointwise_nodes:
        if len(_block_dims(env, node, block_id)) < len(
            _block_dims(env, previous, block_id)
        ):
            return False
        if not _op_keeps_axis(env, node, previous, block_id):
            return False
        previous = node
    return True


def _block_dims(
    env: CompileEnvironment, node: torch.fx.Node, block_id: int
) -> list[int]:
    """The axes of ``node`` that belong to a tile or full slice."""
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor):
        return []
    return [
        i for i, size in enumerate(value.shape) if env.get_block_id(size) == block_id
    ]


def _op_keeps_axis(
    env: CompileEnvironment,
    node: torch.fx.Node,
    previous: torch.fx.Node,
    block_id: int,
) -> bool:
    """Indices must stay within a piece and views must keep its runs of elements.

    Equal tracing hints can leave the input shape on a view that requested
    another order. Check the shape arguments too, in particular after a
    transpose. Splitting a permute alone just moves the axis.
    """
    if node.target in (
        torch.ops.aten.gather.default,
        torch.ops.aten.slice.Tensor,
        torch.ops.aten.select.int,
    ):
        dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
        return (
            isinstance(dim, int)
            and env.get_block_id(previous.meta["val"].size(dim)) != block_id
        )
    if node.target not in (torch.ops.aten.view.default, torch.ops.aten.reshape.default):
        return True
    before = previous.meta["val"].shape
    after = node.meta["val"].shape
    src = _block_dims(env, previous, block_id)
    dst = _block_dims(env, node, block_id)
    if len(src) != 1 or len(dst) != 1:
        return False
    requested = node.args[1]
    assert isinstance(requested, (list, tuple))
    size = requested[dst[0]]
    if isinstance(size, torch.fx.Node):
        size = size.meta["val"]
    if not isinstance(size, (int, torch.SymInt)):
        return False
    if type(size) is int:
        if size != -1 and size != env.static_kernel_tensor_extent(before[src[0]]):
            return False
    elif env.get_block_id(size) != block_id:
        return False
    return env.known_equal(
        math.prod(before[src[0] + 1 :]), math.prod(after[dst[0] + 1 :])
    )


def _slice_input_dim(
    env: CompileEnvironment,
    boundary: torch.fx.Node,
    pointwise_nodes: list[torch.fx.Node],
    block_id: int | None,
    value_dim: int,
) -> int | None:
    """Find the slice's unique axis at every op back to the chain head.

    Each occurrence of the head gets its piece. Other operands stay
    whole, so they must broadcast over the split axis, including after
    a view or reduction has moved it.
    """
    previous = boundary
    halved = {boundary, *pointwise_nodes}
    head = boundary.meta["val"]
    if block_id is None:
        # An accumulator can have a literal width, e.g. the full N
        # of a matmul. Track it positionally through pointwise ops.
        head_dims = [value_dim]
    else:
        head_dims = _block_dims(env, boundary, block_id)
        if len(head_dims) != 1:
            return None
    for node in pointwise_nodes:
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor):
            return None
        if block_id is None:
            target = node.target
            if not (
                target in _PYTHON_POINTWISE_TARGETS
                or (
                    isinstance(target, torch._ops.OpOverload)
                    and torch.Tag.pointwise in target.tags
                )
            ):
                return None
            axis = value_dim
            if (
                value.ndim != head.ndim
                or axis >= value.ndim
                or not env.known_equal(head.size(axis), value.size(axis))
            ):
                return None
        else:
            dims = _block_dims(env, node, block_id)
            if len(dims) != 1 or not _op_keeps_axis(env, node, previous, block_id):
                return None
            (axis,) = dims
        previous = node
        for operand in _tensor_input_nodes(node):
            if operand in halved:
                continue
            operand_val = operand.meta["val"]
            dim = axis - (value.ndim - operand_val.ndim)
            if dim >= 0 and not env.known_equal(operand_val.shape[dim], 1):
                return None
    return head_dims[0]


def _find_split_dim_for_block(
    value: torch.Tensor,
    env: CompileEnvironment,
    block_id: int,
    split_factor: int,
) -> int | None:
    """Find a dim matching block_id that is divisible by split_factor."""
    for dim in range(value.dim() - 1, -1, -1):
        size = value.size(dim)
        if env.get_block_id(size) == block_id and size % split_factor == 0:
            return dim
    return None


def _new_node(
    graph: torch.fx.Graph,
    target: object,
    args: tuple[object, ...],
    base_meta: dict[str, object],
    val: torch.Tensor,
) -> torch.fx.Node:
    node = graph.call_function(
        cast("Callable[..., object]", target),
        # pyrefly: ignore [bad-argument-type]
        args,
    )
    node.meta = {**base_meta, "val": val}
    _set_lowering(node)
    return node


def _set_lowering(node: torch.fx.Node) -> None:
    from .aten_lowering import aten_lowering_dispatch

    if node.target in aten_lowering_dispatch:
        node.meta["lowering"] = aten_lowering_dispatch[node.target](node)
