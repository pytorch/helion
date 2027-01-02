from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import sympy
import torch
from torch.fx.experimental import proxy_tensor

from .. import exc
from .._compiler.ast_extension import expr_from_string
from .._compiler.compile_environment import CompileEnvironment
from .._compiler.host_function import HostFunction
from .._compiler.host_function import SymbolOrigin
from .._compiler.indexing_strategy import tile_id_expr
from .._compiler.variable_origin import BlockSizeOrigin
from .._compiler.variable_origin import GridOrigin
from .._compiler.variable_origin import TileBeginOrigin
from .._compiler.variable_origin import TileCountOrigin
from .._compiler.variable_origin import TileEndOrigin
from .._compiler.variable_origin import TileIdOrigin
from .._utils import cdiv
from . import _decorators

if TYPE_CHECKING:
    import ast

    from .._compiler.inductor_lowering import CodegenState
    from .ref_tile import RefTile
    from .tile_interface import TileInterface


def _register_tile_symbol_origin(
    symbol: torch.SymInt,
    tile_index: int,
    origin_type: type[GridOrigin] = GridOrigin,
) -> None:
    """Register the origin for a tile-related symbol so it can be resolved during codegen."""
    HostFunction.current().expr_to_origin[symbol._sympy_()] = SymbolOrigin(
        origin_type(tile_index)
    )


@_decorators.api(tiles_as_sizes=True)
def tile_index(tile: TileInterface) -> torch.Tensor:
    """
    Retrieve the index (a 1D tensor containing offsets) of the given tile.
    This can also be written as: `tile.index`.

    Example usage::

        @helion.kernel
        def arange(length: int, device: torch.device) -> torch.Tensor:
            out = torch.empty(length, dtype=torch.int32, device=device)
            for tile in hl.tile(length):
                out[tile] = tile.index
            return out
    """
    raise exc.NotInsideKernel


@_decorators.register_fake(tile_index)
def _(tile: torch.SymInt) -> torch.Tensor:
    assert isinstance(tile, torch.SymInt)
    # Decide at TRACE time, like the other tile ops: codegen runs after
    # device-IR analysis, too late for its pointwise flatten re-registration
    # to see the choice disabled, or (a backend that reflattens pointwise
    # tiles) deferred (_disable_flatten_get_tile).
    _disable_flatten_get_tile(tile, per_element=True)
    env = CompileEnvironment.current()
    base = torch.empty(
        [tile], dtype=env.backend.tile_index_dtype(env.index_dtype), device=env.device
    )
    return env.new_index_result(base, [tile])


@_decorators.codegen(tile_index, "common")
def _(state: CodegenState) -> ast.AST:
    index = _disable_flatten_get_tile(state.proxy_arg(0), state, per_element=True)
    return expr_from_string(state.codegen.index_var(index))


@_decorators.ref(tile_index)
def _(tile: RefTile) -> torch.Tensor:
    return tile.index


@_decorators.api(tiles_as_sizes=True)
def tile_begin(tile: TileInterface) -> int:
    """
    Retrieve the start offset of the given tile.
    This can also be written as: `tile.begin`.
    """
    raise exc.NotInsideKernel


@_decorators.register_fake(tile_begin)
def _(tile: torch.SymInt) -> torch.SymInt:
    index = _disable_flatten_get_tile(tile)  # update config spec if needed
    result = CompileEnvironment.current().cached_create_unbacked_symint(
        ("tile_begin", tile)
    )
    _register_tile_symbol_origin(result, index, TileBeginOrigin)
    return result


def _resolve_tile_block_id(
    tile: torch.SymInt, state: CodegenState | None = None
) -> int | None:
    env = CompileEnvironment.current()
    index = env.get_block_id(tile)

    expr = getattr(getattr(tile, "node", None), "_expr", None)
    if not isinstance(expr, sympy.Expr):
        expr = tile._sympy_()

    origin_info = HostFunction.current().expr_to_origin.get(expr)
    if origin_info is not None and isinstance(
        origin_info.origin, GridOrigin | BlockSizeOrigin
    ):
        index = origin_info.origin.block_id

    if state is None or state.fx_node is None:
        return index
    if index is None:
        return None
    return env.resolve_codegen_block_id(index, state.codegen, state.fx_node.graph)


def _disable_flatten_get_tile(
    tile: object, state: CodegenState | None = None, *, per_element: bool = False
) -> int:
    """Helper to extract tile index from state.

    ``per_element``: the op gives each element its own index (``tile.index``),
    where the other ops give the tile one value (``tile.begin``).
    """
    assert isinstance(tile, torch.SymInt), (type(tile), tile)
    env = CompileEnvironment.current()
    index = _resolve_tile_block_id(tile, state)
    assert index is not None
    if per_element and env.backend.reflattens_pointwise_tiles():
        # A backend that re-offers pointwise flatten choices decodes every
        # element's per-dim indices from the flat offset when it flattens a
        # tile (its reflattens_pointwise_tiles shows the code), so tile.index
        # stays the element's own index there.  The choice waits for the
        # kernel to prove pure pointwise, as that of a partial access does
        # (update_allow_flattened).  Codegen leaves the spec alone: dropping
        # the re-offered choice while the first config is generated fails
        # the next one the search tries with "InvalidConfig: Too many values
        # for config['flatten_loops'], expected 0, got 1".
        if state is None:
            env.config_spec.defer_flatten_loop(index, per_element=True)
        return index
    # The functions in this file can't be used in flattened loops.
    env.config_spec.flatten_loops.disable_block_id(index)
    # Also drop any cute pointwise re-registration candidate for this loop:
    # a spec disabled HERE must never be resurrected (unlike the
    # vector-model partial-access gate, this restriction applies to the
    # cute scalar model too).
    env.config_spec.cute_reflatten_candidates = [
        c for c in env.config_spec.cute_reflatten_candidates if index not in c.block_ids
    ]
    return index


@_decorators.codegen(tile_begin, "common")
def _(state: CodegenState) -> ast.AST:
    index = _disable_flatten_get_tile(state.proxy_arg(0), state)
    return expr_from_string(state.codegen.tile_begin_var(index))


@_decorators.ref(tile_begin)
def _(tile: RefTile) -> int:
    return tile._slice.start


@_decorators.api(tiles_as_sizes=True)
def tile_end(tile: TileInterface) -> int:
    """
    Retrieve the end offset of the given tile.
    For the first 0 to N-1 tiles, this is equivalent to `tile.begin + tile.block_size`.
    For the last tile, this is the end offset passed to `hl.tile()`.
    This can also be written as: `tile.end`.
    """
    raise exc.NotInsideKernel


@_decorators.register_fake(tile_end)
def _(tile: torch.SymInt) -> torch.SymInt:
    index = _disable_flatten_get_tile(tile)  # update config spec if needed
    result = CompileEnvironment.current().cached_create_unbacked_symint(
        ("tile_end", tile)
    )
    _register_tile_symbol_origin(result, index, TileEndOrigin)
    return result


@_decorators.codegen(tile_end, "common")
def _(state: CodegenState) -> ast.AST:
    index = _disable_flatten_get_tile(state.proxy_arg(0), state)
    return expr_from_string(state.codegen.tile_end_expr(index))


@_decorators.ref(tile_end)
def _(tile: RefTile) -> int:
    return tile._slice.stop


@_decorators.api(tiles_as_sizes=True)
def tile_block_size(tile: TileInterface) -> int:
    """
    Retrieve block size of a given tile, usually set the autotuner.
    This can also be written as: `tile.block_size`.
    """
    raise exc.NotInsideKernel


_EXPLICIT_BLOCK_SIZE = "_helion_explicit_block_size"


@_decorators.register_fake(tile_block_size)
def _(tile: torch.SymInt) -> torch.SymInt:
    return torch.SymInt(tile.node)


@_decorators.register_to_device_ir(tile_block_size)
def _(tracer: proxy_tensor.PythonKeyTracer, tile: torch.SymInt) -> torch.SymInt:
    # ATen rebuilds SymInt wrappers before factory dispatch. Mark a
    # private copy of the node so that x[tile].size(0), which shares the
    # original symbol, still names the live tile. Both lower through the
    # original proxy, including when the size is read in a nested graph.
    if CompileEnvironment.current().codegen_name != "triton":
        # Other backends still use the marker on the wrapper for
        # hl.full. Keep their original SymNode and proxy identity.
        size = torch.SymInt(tile.node)
        setattr(size, _EXPLICIT_BLOCK_SIZE, True)
        return size
    size = torch.SymInt(copy.copy(tile.node))
    setattr(size.node, _EXPLICIT_BLOCK_SIZE, True)
    proxy_tensor.set_proxy_slot(size, tracer, proxy_tensor.get_proxy_slot(tile, tracer))
    return size


@_decorators.ref(tile_block_size)
def _(tile: RefTile) -> int:
    return tile._block_size


@_decorators.api(tiles_as_sizes=True)
def tile_count(tile: TileInterface) -> int:
    """
    Retrieve the number of tiles along the given tile dimension.
    This is equivalent to ``cdiv(tile_end, tile.block_size)`` when iterating
    from 0, and more generally ``cdiv(end - begin, block_size)`` for an
    iteration space [begin, end).

    This can also be written as: `tile.count`.
    """
    raise exc.NotInsideKernel


@_decorators.register_fake(tile_count)
def _(tile: torch.SymInt) -> torch.SymInt:
    index = _disable_flatten_get_tile(tile)
    result = CompileEnvironment.current().cached_create_unbacked_symint(
        ("tile_count", tile)
    )
    _register_tile_symbol_origin(result, index, TileCountOrigin)
    return result


@_decorators.codegen(tile_count, "common")
def _(state: CodegenState) -> ast.AST:
    index = _disable_flatten_get_tile(state.proxy_arg(0), state)
    # Use device loop metadata to compute cdiv(end - begin, block_size)
    loop_info = state.codegen.active_device_loops[index][-1].block_id_to_info[index]
    if (count := loop_info.root_tile_count) is not None:
        return expr_from_string(count)
    begin_var = loop_info.begin_var_name or "0"
    end_var = loop_info.end_var_name
    assert end_var is not None
    block_size_var = state.device_function.block_size_var(index)
    if block_size_var is None:
        block_size_var = "1"
    backend = CompileEnvironment.current().backend
    extent = f"({end_var}) - ({begin_var})"
    return expr_from_string(backend.cdiv_expr(extent, block_size_var, is_device=True))


@_decorators.ref(tile_count)
def _(tile: RefTile) -> int:
    return cdiv(tile._extent_end - tile._extent_begin, tile._block_size)


@_decorators.api(tiles_as_sizes=True)
def tile_id(tile: TileInterface) -> int:
    """
    Retrieve tile_id of a given tile or list of tiles.
    This is equivalent to `tile.begin // tile.block_size`.
    This can also be written as: `tile.id`.
    """
    raise exc.NotInsideKernel


@_decorators.register_fake(tile_id)
def _(tile: torch.SymInt) -> torch.SymInt:
    index = _disable_flatten_get_tile(tile)  # update config spec if needed
    assert isinstance(tile, torch.SymInt)
    result = CompileEnvironment.current().cached_create_unbacked_symint(
        ("tile_id", tile)
    )
    _register_tile_symbol_origin(result, index, TileIdOrigin)
    return result


@_decorators.codegen(tile_id, "common")
def _(state: CodegenState) -> ast.AST:
    index = _disable_flatten_get_tile(state.proxy_arg(0), state)
    offset = state.codegen.tile_begin_var(index)
    block_size = state.device_function.block_size_var(index)
    if block_size is None:
        expr_str = offset
    else:
        expr_str = tile_id_expr(offset, block_size, index)
    return expr_from_string(expr_str)


@_decorators.ref(tile_id)
def _(tile: RefTile) -> int:
    return tile._slice.start // tile._block_size
