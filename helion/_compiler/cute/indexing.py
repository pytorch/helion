from __future__ import annotations

import dataclasses
import operator
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx import Node

from ...language.memory_ops import load
from ...language.tile_ops import tile_begin
from ...language.tile_ops import tile_index
from ...language.view_ops import subscript

if TYPE_CHECKING:
    import ast

    from ..compile_environment import CompileEnvironment


@dataclasses.dataclass(frozen=True)
class CuteAffineRangeIndex:
    base: object
    factor: int
    step: object
    dtype: torch.dtype


@dataclasses.dataclass(frozen=True)
class CutePackedAffineLoad:
    terms: tuple[ast.AST, ...]


@dataclasses.dataclass(frozen=True)
class CuteSortableLoad:
    node: Node
    # The statements that the load joins, and those that it stands behind.
    statements: list[ast.AST]
    ahead: tuple[ast.AST, ...]
    expr: ast.AST
    tensor: torch.Tensor
    value: torch.Tensor
    extra_mask: torch.Tensor | None
    tensor_name: str
    index_exprs: tuple[str, ...]
    mask_expr: str | None
    dtype: torch.dtype


@dataclasses.dataclass(frozen=True)
class CuteScalarLoadSite:
    """Address pieces of a lowered scalar load.

    Recorded on the load's FX node so a split or store can re-read
    the same tile at other coordinates.
    """

    tensor_name: str
    index_exprs: tuple[str, ...]
    mask_expr: str | None
    # ``mask_expr`` folds in ``hl.load(..., extra_mask=...)`` evaluated at this
    # thread's own coordinates. Another element needs its own mask.
    has_extra_mask: bool
    eviction_suffix: str
    # Per load-output dim: ``(tensor_dim, block_id)``; ``None`` for a new unit
    # axis from a ``None`` subscript. ``block_id`` is ``None`` when the dim's
    # address is not a block index (partial slice, size-1 tensor dim, ...).
    # A gather with slices has no mapping for the whole tile.
    output_dims: tuple[tuple[int, int | None] | None, ...] | None


CUTE_SCALAR_LOAD_SITE_META = "cute_scalar_load_site"
# The lanes of the preceding store that must finish before an index load.
CUTE_GATHER_INDEX_BARRIER = "cute_gather_index_barrier"


@dataclasses.dataclass(frozen=True)
class CutePackedTerms:
    terms: tuple[ast.AST, ...]


@dataclasses.dataclass(frozen=True)
class CuteShapeChainView:
    node: Node


_CUTE_SHAPE_CHAIN_TARGETS = frozenset(
    {
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.view.default,
        torch.ops.aten.expand.default,
        torch.ops.aten.permute.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.clone.default,
    }
)


def is_cute_shape_chain_target(target: object) -> bool:
    return target in _CUTE_SHAPE_CHAIN_TARGETS


def is_cute_direct_iota_index(node: object) -> bool:
    """Whether *node* is the zero-based, unit-stride iota for a tile axis."""
    if not isinstance(node, Node) or node.op != "call_function":
        return False
    if node.target is not torch.ops.prims.iota.default:
        return False
    start = node.kwargs.get("start", 0)
    step = node.kwargs.get("step", 1)
    return isinstance(start, int) and start == 0 and isinstance(step, int) and step == 1


def unwrap_cute_broadcast_index(node: object) -> Node | None:
    """Recover an integer coordinate through singleton axes and widening casts.

    Adding axes around a vector index does not change its element addresses.
    An integer widening also preserves them. Narrowing, partial slices and
    expanded/repeated coordinates retain the scalar access path.
    """
    integers = {torch.int8, torch.int16, torch.int32, torch.int64}
    while isinstance(node, Node) and node.op == "call_function":
        if node.target is subscript:
            if len(node.args) != 2 or node.kwargs:
                return None
            source, indices = node.args
            if not isinstance(source, Node) or not isinstance(indices, (list, tuple)):
                return None
            value = source.meta.get("val")
            if (
                not isinstance(value, torch.Tensor)
                or sum(index is not None for index in indices) != value.ndim
                or any(index is not None and index != slice(None) for index in indices)
            ):
                return None
            node = source
        elif node.target is torch.ops.prims.convert_element_type.default:
            if len(node.args) != 2 or node.kwargs:
                return None
            source, dtype = node.args
            if not isinstance(source, Node):
                return None
            value = source.meta.get("val")
            if (
                not isinstance(value, torch.Tensor)
                or not isinstance(dtype, torch.dtype)
                or value.dtype not in integers
                or dtype not in integers
                or value.dtype.itemsize > dtype.itemsize
            ):
                return None
            node = source
        else:
            return node
    return node if isinstance(node, Node) else None


def is_cute_unit_stride_iota_index(node: object) -> bool:
    """Whether *node* is a unit-stride iota with only a scalar offset applied."""
    if not isinstance(node, Node) or node.op != "call_function":
        return False
    if node.target is torch.ops.prims.iota.default:
        step = node.kwargs.get("step", 1)
        return isinstance(step, int) and step == 1
    if node.target not in {
        operator.add,
        operator.sub,
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
    }:
        return False
    lhs, rhs = node.args[:2]

    def is_scalar(value: object) -> bool:
        if isinstance(value, Node):
            value = value.meta.get("val")
        return isinstance(value, (int, torch.SymInt))

    if node.target is torch.ops.aten.add.Tensor:
        alpha = node.kwargs.get("alpha", 1)
        return (
            is_cute_unit_stride_iota_index(lhs)
            and is_scalar(rhs)
            or (
                isinstance(alpha, int)
                and alpha == 1
                and is_scalar(lhs)
                and is_cute_unit_stride_iota_index(rhs)
            )
        )
    if node.target is operator.add:
        return (
            is_cute_unit_stride_iota_index(lhs)
            and is_scalar(rhs)
            or (is_scalar(lhs) and is_cute_unit_stride_iota_index(rhs))
        )
    return is_cute_unit_stride_iota_index(lhs) and is_scalar(rhs)


def _tile_index_block_id(env: CompileEnvironment, tile_index_node: Node) -> int | None:
    tile_symbol = tile_index_node.args[0]
    if isinstance(tile_symbol, Node):
        tile_symbol = tile_symbol.meta.get("val")
    if isinstance(tile_symbol, torch.SymInt):
        sym = tile_symbol._sympy_()
        for block in env.block_sizes:
            if block.symbol() == sym:
                return block.block_id
    if isinstance(tile_symbol, (int, torch.SymInt)):
        return env.resolve_block_id(tile_symbol)
    return None


def match_cute_flat_row_tile_index(
    env: CompileEnvironment,
    node: object,
) -> tuple[Node, tuple[int | torch.SymInt, ...]] | None:
    """Match a 1-D flat index ``row_offset(outer_tiles) + tile.index`` whose
    non-lane terms are independent of ``tile`` and carry explicit integer/SymInt
    factors: ``(tile_index node, factors)``, or ``None``.

    Used for flattened scatter/shuffle stores (e.g. ``out0[tile_x.index +
    784 * (tile_y.index // 2) + 45472 * (tile_y.index % 2) + 90944 *
    tile_z.index + 22736]``) where every outer term is a multiple of V so the
    V lanes along ``tile_x`` address V consecutive aligned elements of ``out0``.
    """

    def _scalar(value: object) -> int | torch.SymInt | None:
        if isinstance(value, Node):
            value = value.meta.get("val")
        return value if isinstance(value, (int, torch.SymInt)) else None

    summands: list[tuple[object, int]] = []

    def _collect(term: object, sign: int) -> bool:
        unwrapped = unwrap_cute_broadcast_index(term)
        if unwrapped is None:
            summands.append((term, sign))
            return True
        if unwrapped.op == "call_function" and unwrapped.kwargs.get("alpha", 1) == 1:
            if unwrapped.target in (operator.add, torch.ops.aten.add.Tensor):
                if len(unwrapped.args) < 2:
                    return False
                return _collect(unwrapped.args[0], sign) and _collect(
                    unwrapped.args[1], sign
                )
            if unwrapped.target in (operator.sub, torch.ops.aten.sub.Tensor):
                if len(unwrapped.args) < 2:
                    return False
                return _collect(unwrapped.args[0], sign) and _collect(
                    unwrapped.args[1], -sign
                )
        summands.append((unwrapped, sign))
        return True

    if not _collect(node, 1) or len(summands) < 2:
        return None
    tile_nodes = [
        (idx, term)
        for idx, (term, sign) in enumerate(summands)
        if sign == 1
        and isinstance(term, Node)
        and term.op == "call_function"
        and term.target is tile_index
    ]
    if len(tile_nodes) != 1:
        return None
    tile_pos, tile_node = tile_nodes[0]
    bid = _tile_index_block_id(env, tile_node)
    if bid is None:
        return None

    depends_memo: dict[Node, bool] = {}

    def _depends_on_bid(n: object) -> bool:
        if not isinstance(n, Node):
            return False
        if n in depends_memo:
            return depends_memo[n]
        if n.op == "call_function" and n.target is tile_index:
            res = _tile_index_block_id(env, n) == bid
        else:
            res = any(_depends_on_bid(inp) for inp in n.all_input_nodes)
        depends_memo[n] = res
        return res

    factors: list[int | torch.SymInt] = []
    for idx, (term, _sign) in enumerate(summands):
        if idx == tile_pos:
            continue
        if _depends_on_bid(term):
            return None
        if (s := _scalar(term)) is not None:
            factors.append(s)
            continue
        unwrapped = unwrap_cute_broadcast_index(term)
        if (
            unwrapped is not None
            and unwrapped.op == "call_function"
            and unwrapped.target
            in (operator.mul, torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar)
            and len(unwrapped.args) == 2
        ):
            lhs, rhs = unwrapped.args
            if (s := _scalar(lhs)) is not None:
                factors.append(s)
                continue
            if (s := _scalar(rhs)) is not None:
                factors.append(s)
                continue
        return None
    return tile_node, tuple(factors)


def match_cute_shifted_tile_index(
    node: object,
) -> tuple[Node, tuple[int | torch.SymInt, ...]] | None:
    """Match ``tile.index`` shifted by scalars: ``(tile_index node, shifts)``.

    ``tile.index - c`` reaches indexing as ``sub(tile_index(block), c)``; its
    lane coordinate is the block's own index shifted by the sum of the
    returned terms (added scalars, negated subtracted scalars; empty for a
    bare ``tile.index``).  ``None`` for anything else, including ``alpha != 1``
    scaled adds and shifts by tensors.  The index may be read through whole
    re-reads (``tile.index[None, :]``, the lane coordinate of a subscript
    whose other coordinates are index tensors; ``cute_whole_reread_source``).
    """
    terms: list[int | torch.SymInt] = []

    def scalar(value: object) -> int | torch.SymInt | None:
        if isinstance(value, Node):
            value = value.meta.get("val")
        return value if isinstance(value, (int, torch.SymInt)) else None

    current = node
    while True:
        current = cute_whole_reread_source(current)
        if not isinstance(current, Node) or current.op != "call_function":
            return None
        if current.target is tile_index:
            return current, tuple(terms)
        if current.kwargs.get("alpha", 1) != 1 or len(current.args) < 2:
            return None
        lhs, rhs = current.args[:2]
        if current.target in (operator.sub, torch.ops.aten.sub.Tensor):
            shift = scalar(rhs)
            if shift is None:
                return None
            terms.append(-shift)
            current = lhs
        elif current.target in (operator.add, torch.ops.aten.add.Tensor):
            if (shift := scalar(rhs)) is not None:
                terms.append(shift)
                current = lhs
            elif (shift := scalar(lhs)) is not None:
                terms.append(shift)
                current = rhs
            else:
                return None
        else:
            return None


_CUTE_REMAINDER_TARGETS: frozenset[object] = frozenset(
    {torch.ops.aten.remainder.Scalar, operator.mod}
)


def cute_whole_reread_source(node: object) -> object:
    """The index tensor that ``node`` re-reads whole, else ``node`` itself.

    ``tile.index[None, :]`` reaches indexing as an unmasked ``load`` of the
    index tensor through ``None`` and full-slice entries: every element at
    its own position, behind added unit axes.  The source is returned behind
    its own singleton axes and widening casts
    (``unwrap_cute_broadcast_index``).
    """
    if (
        isinstance(node, Node)
        and node.op == "call_function"
        and node.target is load
        and len(node.args) >= 2
        and (len(node.args) < 3 or node.args[2] is None)
        and isinstance(node.args[1], (list, tuple))
        and all(index is None or index == slice(None) for index in node.args[1])
    ):
        source = unwrap_cute_broadcast_index(node.args[0])
        return source if source is not None else node
    return node


def cute_lane_remainder_terms(
    node: object,
) -> tuple[int | torch.SymInt, tuple[tuple[object, int], ...]] | None:
    """``(d, terms)`` of a remainder index ``e % d`` by a scalar ``d``.

    ``terms`` are the summands of ``e`` with their signs (1 added, -1
    subtracted), each behind singleton axes, widening casts and a full-slice
    re-read of the index.  ``None`` when ``node`` is not a remainder by a
    scalar.
    """
    node = unwrap_cute_broadcast_index(node)
    if (
        node is None
        or node.op != "call_function"
        or node.target not in _CUTE_REMAINDER_TARGETS
        or len(node.args) != 2
        or node.kwargs
    ):
        return None
    dividend, divisor = node.args
    if isinstance(divisor, Node):
        divisor = divisor.meta.get("val")
    if not isinstance(divisor, (int, torch.SymInt)):
        return None
    terms: list[tuple[object, int]] = []

    def visit(term: object, sign: int) -> None:
        unwrapped = unwrap_cute_broadcast_index(term)
        if unwrapped is None or unwrapped.op != "call_function":
            terms.append((term, sign))
            return
        # ``tile.index[:, None]`` re-reads the index tensor whole.  The
        # remainder's terms look through it here, and a lane coordinate that
        # is such a re-read does in ``match_cute_shifted_tile_index``: in
        # ``unwrap_cute_broadcast_index`` it would also turn the direct iota
        # sites that read such a re-read into packets, which nothing covers.
        term = cast("Node", cute_whole_reread_source(unwrapped))
        if term.kwargs.get("alpha", 1) != 1 or len(term.args) != 2:
            terms.append((term, sign))
            return
        lhs, rhs = term.args
        if term.target in (operator.add, torch.ops.aten.add.Tensor):
            visit(lhs, sign)
            visit(rhs, sign)
        elif term.target in (operator.sub, torch.ops.aten.sub.Tensor):
            visit(lhs, sign)
            visit(rhs, -sign)
        else:
            terms.append((term, sign))

    visit(dividend, 1)
    return divisor, tuple(terms)


def match_cute_lane_remainder(node: object) -> tuple[Node, ...] | None:
    """The tile indices added into ``e`` of a remainder index ``e % d``.

    ``x[e // d, e % d]`` with ``e = row * d + tile.index`` reads a flat
    element ``e`` through the rows of ``d`` contiguous elements of a
    de-linearized view.  The remainder is the lane coordinate of a packet
    whose candidate lane blocks are the ``tile_index`` nodes this returns:
    the ones ``e`` adds (not subtracts) as a term of its sum
    (``cute_lane_remainder_terms``).  ``None`` when ``node`` is not a
    remainder by a scalar.  Whether the packet is contiguous (the other
    terms and ``d`` multiples of the vector width) is proved on the lowered
    expression, not here.
    """
    parts = cute_lane_remainder_terms(node)
    if parts is None:
        return None
    return tuple(
        term
        for term, sign in parts[1]
        if sign > 0 and isinstance(term, Node) and term.target is tile_index
    )


def _match_constant_multiple(value: object) -> tuple[object, int]:
    if (
        isinstance(value, Node)
        and value.op == "call_function"
        and value.target in (operator.mul, torch.ops.aten.mul.Tensor)
    ):
        lhs, rhs = value.args
        if isinstance(lhs, int) and lhs > 0:
            return rhs, lhs
        if isinstance(rhs, int) and rhs > 0:
            return lhs, rhs
    return value, 1


def match_cute_affine_range_iota(node: Node) -> CuteAffineRangeIndex | None:
    if node.op != "call_function" or node.target is not torch.ops.prims.iota.default:
        return None

    start = node.kwargs.get("start", 0)
    step = node.kwargs.get("step", 1)
    dtype = node.kwargs.get("dtype")
    if not isinstance(dtype, torch.dtype):
        return None
    if step != 1:
        return None

    (length_arg,) = node.args
    length_base, length_factor = _match_constant_multiple(length_arg)
    start_base, start_factor = _match_constant_multiple(start)
    if length_factor <= 1 or length_factor != start_factor:
        return None
    if not (
        isinstance(start_base, Node)
        and start_base.op == "call_function"
        and start_base.target is tile_begin
        and len(start_base.args) == 1
        and start_base.args[0] == length_base
    ):
        return None

    return CuteAffineRangeIndex(
        base=length_base,
        factor=length_factor,
        step=step,
        dtype=dtype,
    )


def match_cute_stack_reshape_rhs(node: Node) -> tuple[tuple[Node, ...], int] | None:
    current = node
    while current.op == "call_function" and current.target in (
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.view.default,
    ):
        source = current.args[0]
        if not isinstance(source, Node):
            return None
        current = source

    if (
        current.op != "call_function"
        or current.target is not torch.ops.aten.stack.default
    ):
        return None

    tensors = current.args[0]
    dim = current.args[1] if len(current.args) > 1 else current.kwargs.get("dim", 0)
    if not isinstance(tensors, (list, tuple)) or not isinstance(dim, int):
        return None
    if len(tensors) <= 1 or not all(isinstance(tensor, Node) for tensor in tensors):
        return None

    first = cast("Node", tensors[0])
    first_val = first.meta.get("val")
    expected_dim = 1
    if isinstance(first_val, torch.Tensor):
        expected_dim = first_val.ndim - 1
        dim %= first_val.ndim + 1
    if dim != expected_dim:
        return None
    return tuple(cast("Node", tensor) for tensor in tensors), len(tensors)


def match_cute_duplicate_stack_reshape_rhs(node: Node) -> tuple[Node, int] | None:
    matched = match_cute_stack_reshape_rhs(node)
    if matched is None:
        return None
    tensors, factor = matched
    first = tensors[0]
    if not all(tensor == first for tensor in tensors[1:]):
        return None
    return first, factor
