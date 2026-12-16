"""Metal-backend codegen for ops defined in ``helion.language.loops`` and
``helion.language.tile_ops``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...language import _decorators
from ...language.loops import _codegen_loop_helper
from ...language.loops import tile
from ...language.tile_ops import _disable_flatten_get_tile
from ...language.tile_ops import tile_index
from ..ast_extension import expr_from_string
from ..compile_environment import CompileEnvironment

if TYPE_CHECKING:
    import ast

    from ..inductor_lowering import CodegenState


@_decorators.codegen(tile, "metal")
def _(state: CodegenState) -> ast.AST:
    # A root hl.tile's third argument is its block size, which the strategy
    # already holds and no strategy takes for a step (_root_grid_steps).
    # Metal drops it here, as it did while the flattened strategy read it as
    # one.  The flattened element loop therefore does not ask Metal whether
    # the block size's expression can be printed
    # (FlattenedTileStrategy._require_named_block_sizes): a kernel that ties
    # its block size to a value without a source keeps rendering on Metal.
    begin_or_end, end_or_none, _ = state.proxy_args
    return _codegen_loop_helper(
        state._replace(proxy_args=[begin_or_end, end_or_none, None])
    )


@_decorators.codegen(tile_index, "metal")
def _(state: CodegenState) -> ast.AST:
    # Metal keeps its loop indices as ``uint``, but tile.index is a tensor of
    # the signed index dtype.  Read the index variable as that dtype, or
    # arithmetic on it wraps: ``tile.index - 3 >= 0`` would be true for every
    # index.  Addresses keep using the unsigned index variable.
    index = _disable_flatten_get_tile(state.proxy_arg(0), state)
    env = CompileEnvironment.current()
    return expr_from_string(
        env.backend.cast_expr(
            state.codegen.index_var(index), env.backend.dtype_str(env.index_dtype)
        )
    )
