"""Retain packed-byte provenance from a proved scaled contraction.

This is a narrower consumer of ``scaled_contraction``'s arithmetic proof. The
native format has eight ordered packed bytes and one E4M3 scale per logical
K=16 group. Recipes contain integer coordinates and metadata constants only;
memory indirection, predicates and opaque calls remain on the BF16 path.
"""

from __future__ import annotations

from dataclasses import dataclass
import operator
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch

from ...language import _tracing_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from ...language.quantized_ops import float4_e2m1fn_x2_to_float32
from ..compile_environment import CompileEnvironment
from ..host_function import HostFunction
from ..indexing_strategy import subscript_tile_info
from ..variable_origin import TileBeginOrigin

if TYPE_CHECKING:
    from collections.abc import Mapping

    from torch.fx import Node

    from .scaled_contraction import _ScaledPair


BLOCK_SCALED_PROVENANCE = "cute_block_scaled_provenance"


@dataclass(frozen=True)
class IntegerRecipe:
    operation: str
    operands: tuple[IntegerRecipe, ...] = ()
    value: int | sympy.Expr = 0
    bits: int = 64


@dataclass(frozen=True)
class PackedOperand:
    tensor: torch.Tensor
    scale: torch.Tensor
    byte_indices: tuple[tuple[IntegerRecipe, ...], ...]
    scale_indices: tuple[IntegerRecipe, ...]
    row_axis: int


def same_packed_operand(a: PackedOperand, b: PackedOperand) -> bool:
    """Identity-safe equality for two :class:`PackedOperand` descriptors.

    Compares ``tensor`` and ``scale`` by Python identity rather than ``==``
    (which invokes ``Tensor.__eq__`` on ``FakeTensor`` instances and raises on
    multi-element tensors).
    """
    return (
        a.tensor is b.tensor
        and a.scale is b.scale
        and a.row_axis == b.row_axis
        and a.byte_indices == b.byte_indices
        and a.scale_indices == b.scale_indices
    )


@dataclass(frozen=True)
class BlockScaledProvenance:
    lhs: PackedOperand
    rhs: PackedOperand
    group_axis: int
    loop_graph_id: int
    fact_id: int
    operand_fingerprint: tuple[object, ...]


def operand_fingerprint(
    operands: tuple[Node, Node], *, budget: int = 4096
) -> tuple[object, ...] | None:
    """Seal the successful arithmetic proof across later FX graph copies.

    Number dependencies once in postorder rather than expanding shared DAGs.
    Any later arithmetic, index, mask or dtype edit invalidates provenance,
    but for the one edit that lowering itself makes between the proof and
    the plan: ``remove_unnecessary_tile_index`` turns a ``tile.index`` that
    is a whole subscript of a load into the tile, in a list of subscripts.
    The seal reads a load's subscripts as lowering leaves them, so that
    ``a[m.index, k, byte]`` keeps the proof of ``a[m, k, byte]``.
    """
    memo: dict[torch.fx.Node, int] = {}
    definitions: list[object] = []
    remaining = budget
    declined = False

    def visit(value: object, depth: int = 0) -> object:
        nonlocal remaining, declined
        remaining -= 1
        if remaining < 0 or depth > 128:
            declined = True
            return None
        if isinstance(value, torch.fx.Node):
            if value not in memo:
                arguments = value.args
                if value.target is memory_ops.load:
                    subscripts = arguments[1]
                    assert isinstance(subscripts, (list, tuple))
                    arguments = (
                        arguments[0],
                        [subscript_tile(index) for index in subscripts],
                        *arguments[2:],
                    )
                arguments = visit(arguments, depth + 1)
                keywords = visit(dict(value.kwargs), depth + 1)
                metadata = value.meta.get("val")
                typed = (
                    (str(metadata.dtype), tuple(map(str, metadata.shape)))
                    if isinstance(metadata, torch.Tensor)
                    else None
                )
                memo[value] = len(definitions)
                definitions.append((value.op, value.target, arguments, keywords, typed))
            return ("node", memo[value])
        if isinstance(value, (list, tuple)):
            return (
                type(value).__name__,
                tuple(visit(item, depth + 1) for item in value),
            )
        if isinstance(value, dict):
            return (
                "dict",
                tuple(
                    (visit(key, depth + 1), visit(item, depth + 1))
                    for key, item in value.items()
                ),
            )
        if isinstance(value, slice):
            return (
                "slice",
                visit(value.start, depth + 1),
                visit(value.stop, depth + 1),
                visit(value.step, depth + 1),
            )
        if value is None or isinstance(
            value,
            (int, float, str, torch.dtype, torch.device, torch.SymInt, sympy.Basic),
        ):
            return (type(value).__name__, str(value))
        declined = True
        return None

    result = visit(operands)
    return None if declined else (result, tuple(definitions))


_INTEGER_BINARY: dict[object, str] = {
    operator.add: "add",
    operator.sub: "sub",
    operator.mul: "mul",
    operator.floordiv: "floordiv",
    operator.mod: "mod",
    torch.ops.aten.add.Tensor: "add",
    torch.ops.aten.sub.Tensor: "sub",
    torch.ops.aten.mul.Tensor: "mul",
    torch.ops.aten.remainder.Scalar: "mod",
    torch.ops.aten.remainder.Tensor: "mod",
}


def _integer_bits(node: Node) -> int | None:
    value = node.meta.get("val")
    if isinstance(value, torch.Tensor):
        return {torch.int32: 32, torch.int64: 64}.get(value.dtype)
    if type(value) is int or isinstance(value, torch.SymInt):
        return 64
    return None


def _size_axis(value: object, env: CompileEnvironment) -> int | None:
    if isinstance(value, torch.fx.Node):
        value = value.meta.get("val")
    if isinstance(value, torch.SymInt):
        expression = value._sympy_()
        return next(
            (
                env.canonical_block_id(index)
                for index, block in enumerate(env.block_sizes)
                if expression == sympy.sympify(block.var)
            ),
            None,
        )
    return None


def packed_subscript_coordinate(
    value: object, env: CompileEnvironment
) -> IntegerRecipe | None:
    """A tile element and a tile's scalar begin are different addresses.

    subscript_tile_info reports the owning axis for tile.begin/end/id/count
    as well as an actual tile slice. Only the latter represents the complete
    range of row or group indices. A scalar begin can instead identify a
    proved unit batch, but must not be silently rendered as a row range.
    """
    if not isinstance(value, torch.fx.Node):
        return None
    info = subscript_tile_info(env, value)
    if (
        info is None
        or not env.known_equal(info.offset, 0)
        or info.block_size is not None
    ):
        return None
    axis = env.canonical_block_id(info.block_id)
    bits = 32 if env.index_dtype == torch.int32 else 64
    if _size_axis(value, env) == axis and value.target in (
        _tracing_ops._get_symnode,
        torch.ops.aten.sym_size.int,
    ):
        return IntegerRecipe("coordinate", value=axis, bits=bits)
    val = value.meta.get("val")
    if not isinstance(val, torch.SymInt):
        return None
    origin = HostFunction.current().expr_to_origin.get(val._sympy_())
    if (
        origin is not None
        and isinstance(origin.origin, TileBeginOrigin)
        and env.canonical_block_id(origin.origin.block_id) == axis
        and value.target in (_tracing_ops._get_symnode, tile_ops.tile_begin)
    ):
        return IntegerRecipe("tile_begin", value=axis, bits=bits)
    return None


def packed_store_axis(value: object, env: CompileEnvironment) -> int | None:
    """Recognize a full output axis, including its explicit index tensor plus zero."""
    # subscript_tile_info alone also ascribes an axis to a scalar ID, count
    # or end. For pointwise expressions require tile_index as the actual root;
    # peel only literal integer zero, with no view, broadcast, cast or reshape.
    for _ in range(16):
        if not isinstance(value, torch.fx.Node):
            return None
        coordinate = packed_subscript_coordinate(value, env)
        if coordinate is not None:
            if coordinate.operation == "coordinate" and isinstance(
                coordinate.value, int
            ):
                return coordinate.value
            return None
        if _integer_bits(value) is None or not isinstance(
            value.meta.get("val"), torch.Tensor
        ):
            return None
        if (
            value.target is tile_ops.tile_index
            and len(value.args) == 1
            and not value.kwargs
        ):
            return _size_axis(value.args[0], env)
        if len(value.args) != 2 or value.kwargs:
            return None
        lhs, rhs = value.args
        operation = _INTEGER_BINARY.get(value.target)
        if operation in ("add", "sub") and type(rhs) is int and rhs == 0:
            value = lhs
        elif operation == "add" and type(lhs) is int and lhs == 0:
            value = rhs
        else:
            return None
    return None


def _full_range(node: Node) -> int | None:
    """The literal extent of ``arange(extent)`` counting 0, 1, ... in int32/int64."""
    extent = node.args[0] if len(node.args) == 1 else None
    kw = node.kwargs
    if (
        node.target is not torch.ops.prims.iota.default
        or type(extent) is not int
        or extent <= 0
        or type(kw.get("start")) is not int
        or kw.get("start") != 0
        or type(kw.get("step")) is not int
        or kw.get("step") != 1
        or kw.get("dtype") not in (torch.int32, torch.int64)
    ):
        return None
    return extent


def integer_recipe(
    node: object,
    env: CompileEnvironment,
    *,
    subscript: bool = False,
    budget: int = 512,
    ranges: bool = False,
    leaves: Mapping[Node, IntegerRecipe] | None = None,
) -> IntegerRecipe | None:
    """Translate a bounded, typed integer DAG without evaluating input data.

    ``ranges`` also admits a full ``arange(extent)`` as the coordinate
    ``IntegerRecipe("range", value=extent)``: the K groups of a contraction
    that takes its whole K extent in one operation, where no tile names them.
    ``leaves`` are nodes the caller has proved to be a coordinate of its own:
    each stands for its recipe instead of being translated.
    """
    memo: dict[torch.fx.Node, IntegerRecipe | None] = {}
    remaining = budget
    depth = 0

    def visit(value: object, as_subscript: bool = False) -> IntegerRecipe | None:
        nonlocal remaining, depth
        remaining -= 1
        if remaining < 0 or depth > 128:
            return None
        if type(value) is int:
            return IntegerRecipe("constant", value=value)
        if leaves and isinstance(value, torch.fx.Node) and value in leaves:
            return leaves[value]
        if as_subscript:
            coordinate = packed_subscript_coordinate(value, env)
            if coordinate is not None:
                return coordinate
            if subscript_tile_info(env, value) is not None:
                # Non-element scalar facts cannot stand for an address; a
                # torch tensor of explicit indices is handled below.
                if not isinstance(value, torch.fx.Node) or not isinstance(
                    value.meta.get("val"), torch.Tensor
                ):
                    return None
        if not isinstance(value, torch.fx.Node) or value.op != "call_function":
            return None
        if value in memo:
            return memo[value]
        memo[value] = None
        depth += 1
        result = translate(value)
        depth -= 1
        memo[value] = result
        return result

    def translate(node: Node) -> IntegerRecipe | None:
        bits = _integer_bits(node)
        if (
            node.target is tile_ops.tile_index
            and len(node.args) == 1
            and not node.kwargs
        ):
            axis = _size_axis(node.args[0], env)
            if axis is not None and bits is not None:
                return IntegerRecipe("coordinate", value=axis, bits=bits)
            return None
        if node.target in (memory_ops.load, view_ops.subscript):
            if len(node.args) not in (2, 4) or node.kwargs:
                return None
            if len(node.args) == 4 and node.args[2:] != (None, None):
                return None
            indices = node.args[1]
            if not isinstance(indices, (tuple, list)) or any(
                item is not None and item != slice(None) for item in indices
            ):
                return None
            # This only unwraps a tile-index tensor. A host tensor cannot be
            # translated below, so a tensor load never becomes an integer fact.
            return visit(node.args[0])
        if bits is None:
            return None
        if ranges and (extent := _full_range(node)) is not None:
            return IntegerRecipe("range", value=extent, bits=bits)
        if (
            node.target is torch.ops.prims.convert_element_type.default
            and len(node.args) == 2
            and node.args[1] in (torch.int32, torch.int64)
            and not node.kwargs
        ):
            operand = visit(node.args[0])
            return IntegerRecipe("cast", (operand,), bits=bits) if operand else None
        operation = _INTEGER_BINARY.get(node.target)
        if node.target is torch.ops.aten.div.Tensor_mode and node.kwargs == {
            "rounding_mode": "floor"
        }:
            operation = "floordiv"
        elif node.kwargs:
            return None
        if operation is not None and len(node.args) == 2:
            left, right = (visit(argument) for argument in node.args)
            if left is not None and right is not None:
                return IntegerRecipe(operation, (left, right), bits=bits)
            return None
        if node.target not in (_tracing_ops._get_symnode, torch.ops.aten.sym_size.int):
            return None
        value = node.meta.get("val")
        if type(value) is int:
            return IntegerRecipe("constant", value=value, bits=bits)
        if isinstance(value, torch.SymInt):
            # Metadata expressions may be resolved later, only after the owning
            # input-metadata specialization fact has been registered.
            expression = value._sympy_()
            if not expression.free_symbols.intersection(
                sympy.sympify(block.var) for block in env.block_sizes
            ):
                return IntegerRecipe(
                    "constant", value=cast("sympy.Expr", expression), bits=bits
                )
        return None

    return visit(node, subscript)


def subscript_tile(index: object) -> object:
    """The tile a load's or a store's subscript names.

    ``tile.index`` written as a whole subscript is the tile itself once
    lowering has run (``remove_unnecessary_tile_index``), and a node of its
    own in the traced graph. A matcher that compares a subscript with a
    tile reads it through this, so that it answers alike on both graphs.
    """
    if (
        isinstance(index, torch.fx.Node)
        and index.target is tile_ops.tile_index
        and len(index.args) == 1
        and not index.kwargs
    ):
        return index.args[0]
    return index


def index_dimensions(
    node: object,
    env: CompileEnvironment,
    *,
    ranges: bool = False,
    budget: int = 512,
) -> tuple[frozenset[tuple[str, int]], ...] | None:
    """For each dimension of an index tensor, the coordinates that count
    along it: ``("coordinate", axis)`` for a tile's index and, with
    ``ranges``, ``("range", extent)`` for a full ``arange``.

    ``integer_recipe`` gives the formula of an index and drops its shape:
    ``m.index[:, None]`` and ``m.index[None, :]`` have one recipe. A gather
    whose value has a row axis and a group axis needs both facts. A scalar
    has no dimension. None for an expression the recipe does not follow.
    """
    memo: dict[torch.fx.Node, tuple[frozenset[tuple[str, int]], ...] | None] = {}
    remaining = budget

    def visit(value: object) -> tuple[frozenset[tuple[str, int]], ...] | None:
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            return None
        if type(value) is int:
            return ()
        if not isinstance(value, torch.fx.Node) or value.op != "call_function":
            return None
        if value not in memo:
            memo[value] = None
            dimensions = translate(value)
            shape = value.meta.get("val")
            if dimensions is not None and len(dimensions) != (
                shape.ndim if isinstance(shape, torch.Tensor) else 0
            ):
                dimensions = None
            memo[value] = dimensions
        return memo[value]

    def translate(node: Node) -> tuple[frozenset[tuple[str, int]], ...] | None:
        if (
            node.target is tile_ops.tile_index
            and len(node.args) == 1
            and not node.kwargs
        ):
            axis = _size_axis(node.args[0], env)
            return None if axis is None else (frozenset({("coordinate", axis)}),)
        if node.target in (memory_ops.load, view_ops.subscript):
            if len(node.args) not in (2, 4) or node.kwargs:
                return None
            if len(node.args) == 4 and node.args[2:] != (None, None):
                return None
            indices = node.args[1]
            source = visit(node.args[0])
            if source is None or not isinstance(indices, (tuple, list)):
                return None
            kept = list(source)
            dimensions: list[frozenset[tuple[str, int]]] = []
            for item in indices:
                if item is None:
                    dimensions.append(frozenset())
                elif item == slice(None) and kept:
                    dimensions.append(kept.pop(0))
                else:
                    return None
            return (*dimensions, *kept)
        if ranges and (extent := _full_range(node)) is not None:
            return (frozenset({("range", extent)}),)
        if (
            node.target is torch.ops.prims.convert_element_type.default
            and len(node.args) == 2
            and not node.kwargs
        ):
            return visit(node.args[0])
        binary = (node.target in _INTEGER_BINARY and not node.kwargs) or (
            node.target is torch.ops.aten.div.Tensor_mode
            and node.kwargs == {"rounding_mode": "floor"}
        )
        if binary and len(node.args) == 2:
            left, right = (visit(argument) for argument in node.args)
            if left is None or right is None:
                return None
            # The operands broadcast from their last dimension.
            rank = max(len(left), len(right))
            padded = [
                (frozenset(),) * (rank - len(side)) + side for side in (left, right)
            ]
            return tuple(a | b for a, b in zip(*padded, strict=True))
        if node.target in (_tracing_ops._get_symnode, torch.ops.aten.sym_size.int):
            return ()
        return None

    return visit(node)


def _plain_load(node: object, dtype: torch.dtype) -> Node | None:
    if (
        not isinstance(node, torch.fx.Node)
        or node.target is not memory_ops.load
        or len(node.args) != 4
        or node.args[2:] != (None, None)
        or node.kwargs
        or not isinstance(node.args[0], torch.fx.Node)
    ):
        return None
    tensor = node.args[0].meta.get("val")
    return node if isinstance(tensor, torch.Tensor) and tensor.dtype == dtype else None


def _packed_pair(pair: tuple[Node, Node]) -> Node | None:
    low, high = pair
    if (
        low.target is not operator.getitem
        or high.target is not operator.getitem
        or len(low.args) != 2
        or len(high.args) != 2
        or low.args[1] != 0
        or high.args[1] != 1
        or low.args[0] is not high.args[0]
    ):
        return None
    convert = low.args[0]
    if (
        not isinstance(convert, torch.fx.Node)
        or convert.target is not float4_e2m1fn_x2_to_float32
        or len(convert.args) != 1
        or convert.kwargs
    ):
        return None
    return _plain_load(convert.args[0], torch.float4_e2m1fn_x2)


def _indices(load: Node, env: CompileEnvironment) -> tuple[IntegerRecipe, ...] | None:
    tensor = cast("Node", load.args[0]).meta["val"]
    indices = load.args[1]
    if not isinstance(indices, (list, tuple)) or len(indices) != tensor.ndim:
        return None
    recipes = tuple(integer_recipe(value, env, subscript=True) for value in indices)
    if any(recipe is None for recipe in recipes):
        return None
    return tuple(recipe for recipe in recipes if recipe is not None)


def capture_block_scaled_provenance(
    pairs: list[_ScaledPair],
    *,
    lowered_operands: tuple[Node, Node],
    group_axis: int,
    row_axes: tuple[int, int],
    loop_graph_id: int,
    fact_id: int,
) -> BlockScaledProvenance | None:
    """Consume the successful arithmetic proof before decoded nodes are erased."""
    if len(pairs) != 8:
        return None
    fingerprint = operand_fingerprint(lowered_operands)
    if fingerprint is None:
        return None
    env = CompileEnvironment.current()
    operands: list[PackedOperand] = []
    for side, row_axis in zip(("lhs", "rhs"), row_axes, strict=True):
        terms = [pair.lhs if side == "lhs" else pair.rhs for pair in pairs]
        scales = [pair.lhs_scale if side == "lhs" else pair.rhs_scale for pair in pairs]
        if scales[0] is None or any(scale is not scales[0] for scale in scales[1:]):
            return None
        scale = _plain_load(scales[0].args[0], torch.float8_e4m3fn)
        loads = [_packed_pair(pair) for pair in terms]
        if scale is None or any(load is None for load in loads):
            return None
        checked_loads = [load for load in loads if load is not None]
        tensor = cast("Node", checked_loads[0].args[0]).meta["val"]
        if any(
            cast("Node", load.args[0]).meta["val"] is not tensor
            for load in checked_loads
        ):
            return None
        indices = tuple(_indices(load, env) for load in checked_loads)
        scale_indices = _indices(scale, env)
        if scale_indices is None or any(item is None for item in indices):
            return None
        operands.append(
            PackedOperand(
                tensor=tensor,
                scale=cast("Node", scale.args[0]).meta["val"],
                byte_indices=tuple(item for item in indices if item is not None),
                scale_indices=scale_indices,
                row_axis=row_axis,
            )
        )
    return BlockScaledProvenance(
        *operands,
        group_axis=group_axis,
        loop_graph_id=loop_graph_id,
        fact_id=fact_id,
        operand_fingerprint=fingerprint,
    )
