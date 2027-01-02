"""A pointwise loop over tiles of all axes, in the order of the memory.

::

    for j in hl.tile(n):
        out[:, j] = torch.exp(x[:, j]) * y[:, j]

A block of this loop computes all ``m`` rows of its columns, whatever the config: a tile of
few columns loads a part of each cache line, and one of many leaves most of the device
without a block.  The loop over tiles of both axes ::

    for i, j in hl.tile([m, n]):
        out[i, j] = torch.exp(x[i, j]) * y[i, j]

computes the same, and its tiles can follow the memory.  A loop that the user wrote over
``j, i`` has tiles of both, but no run of elements longer than a row is a tile of it, and
its blocks follow one another down the columns.

The axes get their tiles and their order in the source of the loop, which is bound as a
kernel of its own, as each loop of a kernel with several of them is (``loop_launches.py``).

Role: host rewrite, of a copy of the loop (section 3.3 of ``README.md``).
"""

from __future__ import annotations

import ast
import itertools
import operator
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import torch

from ...language import loops
from ..ast_extension import ExtendedAST
from ..ast_extension import clone_ast
from ..type_info import CallableType
from ..type_info import LiteralType
from ..type_info import TensorType
from ..type_info import TileIndexType

if TYPE_CHECKING:
    from ..compile_environment import CompileEnvironment


class _Dim(NamedTuple):
    """One dim of a host tensor in a subscript, or a new axis (extent 1, stride 0)."""

    index: ast.expr
    extent: int
    stride: int
    block: int | None

    @property
    def is_whole(self) -> bool:
        return isinstance(self.index, ast.Slice) and self.extent != 1


def _info(node: ast.AST) -> object:
    return node._type_info if isinstance(node, ExtendedAST) else None


def _dims(
    env: CompileEnvironment, node: ast.Subscript, tensor: TensorType
) -> list[_Dim] | None:
    """The dims of ``node``, with those that it leaves out, or None where an index is no
    tile, whole slice, number or new axis, or a size is not static."""
    given = node.slice
    value = tensor.proxy()
    sizes = []
    for size in (*value.shape, *value.stride()):
        known = env.static_kernel_tensor_extent(size)
        if known is None:
            return None
        sizes.append(known)
    dims = iter(zip(sizes[: value.ndim], sizes[value.ndim :], strict=True))
    found = []
    for item in given.elts if isinstance(given, ast.Tuple) else [given]:
        info = _info(item)
        block = info.block_id if isinstance(info, TileIndexType) else None
        new_axis = isinstance(info, LiteralType) and info.value is None
        if not (
            new_axis
            or block is not None
            or (isinstance(info, LiteralType) and type(info.value) is int)
            or (
                isinstance(item, ast.Slice)
                and not (item.lower or item.upper or item.step)
            )
        ):
            return None
        found.append(_Dim(item, *((1, 0) if new_axis else next(dims)), block))
    return found + [_Dim(ast.Slice(), *dim, None) for dim in dims]


def is_written_as(loop: ast.For, written: ast.AST) -> bool:
    """Whether ``written``, of the source, is ``loop`` but for the dims that a subscript
    leaves out, which the front end adds."""

    def text(node: ast.AST) -> str:
        node = cast("ast.AST", clone_ast(node))
        for item in ast.walk(node):
            if isinstance(item, ast.Subscript) and isinstance(item.slice, ast.Tuple):
                index = item.slice.elts
                while len(index) > 1 and ast.dump(index[-1]) == ast.dump(ast.Slice()):
                    index.pop()
                if len(index) == 1:
                    item.slice = index[0]
        return ast.dump(node)

    return text(loop) == text(written)


def over_tiles_in_memory_order(
    env: CompileEnvironment, loop: ast.For
) -> ast.For | None:
    """``loop`` over tiles of all axes, those that are next to each other in memory last,
    or None where it is that already or where some store lacks an axis.  The operations of
    the loop have to allow other tiles, which the caller asks."""
    call = loop.iter
    targets = loop.target.elts if isinstance(loop.target, ast.Tuple) else [loop.target]
    if (
        not isinstance(call, ast.Call)
        or call.keywords
        or len(call.args) != 1
        or not isinstance(function := _info(call.func), CallableType)
        or function.value is not loops.tile
        or not all(isinstance(statement, ast.Assign) for statement in loop.body)
        or not all(isinstance(target, ast.Name) for target in targets)
    ):
        return None
    accesses: dict[ast.Subscript, list[_Dim]] = {}
    for statement in loop.body:
        for node in ast.walk(statement):
            if (
                isinstance(node, ast.Subscript)
                and isinstance(info := _info(node.value), TensorType)
                and info.origin.is_host()
            ):
                dims = _dims(env, node, info)
                if dims is None:
                    return None
                accesses[node] = dims
    # Axes of one length are one axis, as they are in the lowering of whole slices.
    whole = {
        node: [dim.extent for dim in dims if dim.is_whole]
        for node, dims in accesses.items()
    }
    extents = {*itertools.chain.from_iterable(whole.values())}
    stores = [node for node in accesses if isinstance(node.ctx, ast.Store)]
    if (
        not stores
        or any({*whole[store]} != extents for store in stores)
        or any(len({*found}) != len(found) for found in whole.values())
    ):
        return None
    taken = {node.id for node in ast.walk(loop) if isinstance(node, ast.Name)}
    names = (f"whole_{number}" for number in itertools.count())
    free = (name for name in names if name not in taken)
    tiles = dict(zip(sorted(extents), free, strict=False))
    axes: dict[str, tuple[int, int]] = {}
    for dim in accesses[stores[0]]:
        if dim.is_whole:
            axes[tiles[dim.extent]] = (dim.stride, dim.extent)
        elif isinstance(dim.index, ast.Name) and dim.block is not None:
            # (The launch alone knows the length of some tiles.)
            size = env.block_sizes[dim.block].size
            if not isinstance(size, (int, torch.SymInt)):
                return None
            extent = env.static_kernel_tensor_extent(size)
            if extent is None:
                return None
            axes[dim.index.id] = (dim.stride, extent)
    order = sorted(axes, key=lambda name: axes[name][0], reverse=True)
    written = [target.id for target in targets if isinstance(target, ast.Name)]
    if (
        len({*written}) != len(written)
        or {*order} != {*written, *tiles.values()}
        or order == written
    ):
        return None

    copy = cast("ast.For", clone_ast(loop))
    for node, new in zip(ast.walk(loop), ast.walk(copy), strict=True):
        if isinstance(node, ast.Subscript) and (dims := accesses.get(node)):
            assert isinstance(new, ast.Subscript)
            items = [
                ast.Name(tiles[dim.extent], ast.Load()) if dim.is_whole else dim.index
                for dim in dims
            ]
            new.slice = items[0] if len(items) == 1 else ast.Tuple(items, ast.Load())
    copy.target = ast.Tuple(
        [ast.Name(name, ast.Store()) for name in order], ast.Store()
    )
    assert isinstance(copy.iter, ast.Call)
    sizes = map(operator.itemgetter(1), map(axes.__getitem__, order))
    copy.iter.args = [ast.List([*map(ast.Constant, sizes)], ast.Load())]
    return copy
