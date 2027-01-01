"""Prove that a CuTe branch condition is the same for every thread of a CTA.

A block-wide barrier (``cute.arch.sync_threads()``) deadlocks in a branch some
threads of the CTA skip, so the barrier passes treat a branch as divergent
unless its condition is proven uniform here: then every thread takes the same
side and a barrier inside it is convergent.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import torch

from ...language import _tracing_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language.atomic_ops import ATOMIC_OPS
from ..compile_environment import CompileEnvironment
from ..host_function import HostFunction
from ..loop_dependency_checker import memory_effects
from ..variable_origin import BlockSizeOrigin
from ..variable_origin import GridOrigin
from ..variable_origin import TileBeginOrigin
from ..variable_origin import TileEndOrigin
from ..variable_origin import TileIdOrigin

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    import sympy

# Python scalar operations: uniform operands give a uniform result.
_SCALAR_OPS = frozenset(
    {
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.floordiv,
        operator.mod,
        operator.neg,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
        operator.eq,
        operator.ne,
        operator.and_,
        operator.or_,
        operator.xor,
        operator.not_,
        _tracing_ops._and,
        _tracing_ops._or,
        _tracing_ops._not,
        _tracing_ops._new_var,
    }
)
# Elementwise operations on 0-d tensors (a loaded flag compared to a constant).
_TENSOR_OPS = frozenset(
    {
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.lt.Scalar,
        torch.ops.aten.lt.Tensor,
        torch.ops.aten.le.Scalar,
        torch.ops.aten.le.Tensor,
        torch.ops.aten.gt.Scalar,
        torch.ops.aten.gt.Tensor,
        torch.ops.aten.ge.Scalar,
        torch.ops.aten.ge.Tensor,
        torch.ops.aten.eq.Scalar,
        torch.ops.aten.eq.Tensor,
        torch.ops.aten.ne.Scalar,
        torch.ops.aten.ne.Tensor,
        torch.ops.aten.logical_and.default,
        torch.ops.aten.logical_or.default,
        torch.ops.aten.logical_not.default,
        torch.ops.prims.convert_element_type.default,
    }
)


def block_uniform(value: object) -> bool:
    """Whether every thread of a CTA computes the FX value ``value`` alike.

    A positive proof that fails closed: literals, block sizes, host scalars
    (tensor sizes, kernel arguments), the index of a top-level ``hl.grid``,
    the ``begin``/``end``/``id`` of a grid tile (one tile per CTA; these ops
    disable flattening, so the tile offset never comes from a thread's flat
    index), a load at such an index of a tensor nothing in the kernel can
    write (``_uniform_load``), and the scalar arithmetic, comparisons and
    Boolean operations over them.  Anything else may differ between
    threads: any other loaded or tensor value, a thread's tile index or
    ``hl.arange`` element, a device loop's tile, a placeholder (a
    loop-carried value may change after the first iteration) or an unknown
    call.
    """
    if isinstance(value, (bool, int, float)):
        return True
    if isinstance(value, (torch.SymInt, torch.SymBool)):
        return _symbolic_block_uniform(value)
    if not isinstance(value, torch.fx.Node) or value.op != "call_function":
        return False
    if value.target is _tracing_ops._get_symnode:
        return _symbolic_block_uniform(value.meta["val"])
    if value.target in (tile_ops.tile_begin, tile_ops.tile_end, tile_ops.tile_id):
        (tile,) = value.args
        if not (
            isinstance(tile, torch.fx.Node) and tile.target is _tracing_ops._get_symnode
        ):
            return False
        block_id = CompileEnvironment.current().get_block_id(tile.meta["val"])
        return _is_grid_block(block_id) and not _is_packed_grid_block(block_id)
    if value.target is memory_ops.load:
        return _uniform_load(value)
    if value.target in _SCALAR_OPS or value.target in _TENSOR_OPS:
        return all(
            block_uniform(arg) for arg in [*value.args, *value.kwargs.values()]
        ) or (
            # A conversion's dtype argument.
            value.target is torch.ops.prims.convert_element_type.default
            and block_uniform(value.args[0])
        )
    return False


def _uniform_load(load: torch.fx.Node) -> bool:
    """Whether every thread issues ``load`` at one element no thread can write.

    The index is literals and uniform scalars only (a tile in it is the
    thread's own index), there is no extra mask, and nothing writes what it reads
    (``loads_none_of``). Then every thread reads the same value whenever it loads it.
    """
    _tensor, index, extra_mask, *_ = load.args
    return (
        extra_mask is None
        and isinstance(index, (list, tuple))
        and all(_uniform_index(item) for item in index)
        and loads_none_of(written_tensors(), load)
    )


def written_tensors() -> list[torch.Tensor] | None:
    """The tensors that the stores and atomics in all graphs of the kernel write, or None if they may write any.

    That is so through a device pointer, and in a distributed kernel: a peer may write
    a tensor during the kernel.
    """
    if CompileEnvironment.current().process_group_name is not None:
        return None
    found: dict[int, torch.Tensor] = {}
    for graph_info in HostFunction.current().device_ir.graphs:
        for node in graph_info.graph.nodes:
            if node.op != "call_function" or (
                node.target is not memory_ops.store and node.target not in ATOMIC_OPS
            ):
                continue
            tensor = _host_value(node.args[0])
            if tensor is None:
                return None
            found[id(tensor)] = tensor
    return [*found.values()]


def loads_none_of(
    written: Sequence[torch.Tensor] | None,
    load: torch.fx.Node,
    *,
    runtime_proof: Callable[[torch.Tensor, torch.Tensor], bool] | None = None,
) -> bool:
    """Whether ``load`` reads none of ``written_tensors``, also not for a tensor of one element in its subscript.

    Every written tensor's possible host-storage origins are proved disjoint
    from every loaded origin. Fresh allocations and bound input-span guards count
    only while their provenance remains valid. By default this is a proof
    for the binding. A new gather wait needs the launcher's proof instead.
    """
    from ..runtime_tensor_guards import tensors_have_proven_disjoint_storage

    if written is None:
        return False
    env = CompileEnvironment.current()
    loaded = [_host_value(effect.target) for effect in memory_effects(load)]
    return all(
        tensor is not None
        and all(
            tensors_have_proven_disjoint_storage(
                env, tensor, other, runtime_proof=runtime_proof
            )
            for other in written
        )
        for tensor in loaded
    )


def may_load_from(load: torch.fx.Node, store: torch.fx.Node) -> bool:
    """Whether ``load``, also an atomic, may read the tensor that ``store`` writes."""
    tensor = _host_value(store.args[0])
    return not loads_none_of(None if tensor is None else [tensor], load)


def _host_value(target: object) -> torch.Tensor | None:
    """The host tensor that ``target`` names, None for anything else."""
    if (
        isinstance(target, torch.fx.Node)
        and target.target is _tracing_ops._host_tensor
        and isinstance(value := target.meta.get("val"), torch.Tensor)
    ):
        return value
    return None


def _uniform_index(item: object) -> bool:
    """Whether a subscript element names one element for every thread."""
    if isinstance(item, int):
        return True
    if not isinstance(item, torch.fx.Node) or not block_uniform(item):
        return False
    # A tile in a subscript is the thread's own index, not its block size.
    return not (
        item.target is _tracing_ops._get_symnode
        and isinstance(_symbol_origin(item.meta["val"]), BlockSizeOrigin)
    )


def _symbolic_block_uniform(value: object) -> bool:
    if isinstance(value, (bool, int, float)):
        return True
    if not isinstance(value, (torch.SymInt, torch.SymBool)):
        return False
    return all(
        _symbol_block_uniform(symbol)
        for symbol in _tracing_ops._val_to_sympy(value).free_symbols
    )


def _symbol_origin(value: object) -> object:
    if not isinstance(value, (torch.SymInt, torch.SymBool)):
        return None
    origin_info = HostFunction.current().expr_to_origin.get(
        _tracing_ops._val_to_sympy(value)
    )
    return None if origin_info is None else origin_info.origin


def _symbol_block_uniform(symbol: sympy.Basic) -> bool:
    origin_info = HostFunction.current().expr_to_origin.get(symbol)
    if origin_info is None:
        return False
    origin = origin_info.origin
    if isinstance(origin, BlockSizeOrigin) or origin.is_host():
        return True
    # An ``hl.grid`` index (block size 1 along every dim, never flattened) or
    # a grid tile's begin/end/id.
    return (
        (
            type(origin) is GridOrigin
            or isinstance(origin, (TileBeginOrigin, TileEndOrigin, TileIdOrigin))
        )
        and _is_grid_block(origin.block_id)
        and not _is_packed_grid_block(origin.block_id)
    )


def _is_packed_grid_block(block_id: int | None) -> bool:
    """A grid axis packed several tiles per CTA: its tile values vary per
    thread sub-group (``cute_tiles_per_block``)."""
    from ..device_function import DeviceFunction
    from .tile_packing import packed_grid_block

    config_spec = CompileEnvironment.current().config_spec
    if block_id is None or not config_spec.cute_tile_pack_counts:
        return False
    packed = packed_grid_block(config_spec, DeviceFunction.current().config)
    return packed is not None and packed[0] == block_id


def _is_grid_block(block_id: int | None) -> bool:
    return block_id is not None and any(
        block_id in block_ids
        for block_ids in HostFunction.current().device_ir.grid_block_ids
    )
