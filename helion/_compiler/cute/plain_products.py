"""Give a kernel that is one plain product the form that the tensor cores take.

    for j, i in hl.tile([n, m]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = acc + hl.dot(x[i, k], w[k, j], out_dtype=torch.float32)
        out[i, j] = acc.to(out.dtype)

is the product ``x @ w``, however its loops and its sum are written. But the tcgen05 GEMM
programs, their search and the staging of their operands
(``stage_unaligned_matmul_operands``) ask for one form of it:

    for i, j in hl.tile([m, n]):
        ...
            acc = hl.dot(x[i, k], w[k, j], acc=acc)

A sum that the kernel adds up itself is left to the warp MMAs of ``cute_mma_dag``, which
have no tile for an extent of K that is not a multiple of 16, and to plain loops there:
BF16 1000 x 1000 x 1000 took 535 us on a GB300 after a search, and 5.9 us in the form
above.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
from typing import TYPE_CHECKING
from typing import cast

import torch
import torch.nn.functional as F

from ... import exc
from ... import language as hl
from ..ast_extension import ExtendedAST
from ..ast_extension import create
from ..compile_environment import CompileEnvironment
from ..compile_environment import warning
from . import mma_support
from ._ast_pass_utils import name_assignment
from .full_slice_matmul import _bound_names
from .full_slice_matmul import _global_reference
from .full_slice_matmul import _global_value
from .full_slice_matmul import _host_prelude
from .full_slice_matmul import _Prelude
from .full_slice_matmul import _resolve_extent
from .full_slice_matmul import _tensor_dimension
from .online_to_3pass import _ext_copy
from .tcgen05.search_plan import _tensor_tma_aligned
from .tcgen05.search_plan import tcgen05_min_n
from .tcgen05.search_plan import tcgen05_shape_rejected
from .tcgen05_config.knobs import _tcgen05_mma_impl_allowed

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..host_function import HostFunction


def _tf32_program_is_faster(m: int, n: int, k: int, *, copies: bool) -> bool:
    """Whether the tensor-core programs compute an FP32 product in less time than plain
    loops.  They start later, and compute 64 rows and 32 columns at least; a thread of a
    plain loop adds up K alone, and one element of it after another where K is no multiple
    of 16.  The best of a search on GB300, in microseconds:

        M x K x N              plain loops    tensor cores
          64 x   64 x   64         1.3             1.8
         128 x  128 x  128         1.5             2.1
         192 x  192 x  192         1.8             2.1
         200 x  256 x  256         2.1             2.3
        4096 x   32 x   64         1.8             1.9
        1024 x 1024 x   16         3.6             3.9
        4096 x 4096 x   16        13.9            14.6
          16 x 1024 x  256         3.6             4.6
          64 x 1024 x   64         3.6             2.3
         256 x  256 x  256         2.3             2.3
        1024 x 1024 x   32         3.6             3.3
           2 x 4096 x 1024        12.5             9.8
          16 x 4096 x  512        11.4             6.2
         128 x  100 x  128         2.0             2.1
         100 x  100 x  100         3.1             2.3
         200 x  200 x  200         9.5             2.3
         256 x  200 x  256        11.9             2.3
          33 x  500 x  700        12.3             3.6
         200 x  300 x   40         5.9             3.1

    ``copies``: TMA loads rows of whole 16-byte packets, and needs a copy with longer rows
    of any other operand.  The plain loops load its elements one by one, and the more of
    them one after another the longer K is.  Without a search, with plain loops and on the
    tensor cores:

        M x N                  1000 x 8       64 x 64      256 x 256
        K = 33                3.1    4.6     2.6    5.1    3.6    5.1
        K = 50                3.6    4.6     4.1    5.1    5.6    5.1
        K = 65                4.6    4.6     5.1    5.1    6.2    5.1
        K = 82                5.1    4.6     5.6    5.1    8.2    5.1

        M x K x N = 64 x 64 x 66             7.2             4.1
                   32 x 512 x 165           41.6             4.6
    """
    if copies:
        return k >= (72 if k % 4 != 0 and m * n < 2**16 else 48) or m * n * k >= 2**24
    return n >= 32 and (
        m * n * k >= 2**24
        or k >= (1024 if m >= 64 else 2048)
        or (k % 16 != 0 and m * n * k >= 1_000_000)
    )


@dataclasses.dataclass(frozen=True)
class _Scope:
    """What the names of a kernel stand for."""

    host: HostFunction
    prelude: _Prelude
    local_names: set[str]

    def value(self, node: ast.AST) -> object:
        return _global_value(node, self.host, self.local_names)

    def is_fp32(self, dtype: ast.expr | None) -> bool:
        """(FP32 is what ``hl.zeros`` and a dot of floats return by default.)"""
        return dtype is None or self.value(dtype) is torch.float32

    def argument(self, name: str) -> torch.Tensor | None:
        value = self.host.params.arguments.get(name)
        return value if isinstance(value, torch.Tensor) else None


# What these return for an element depends on that element of their arguments alone.
_ELEMENTWISE = (
    torch.abs,
    torch.clamp,
    torch.cos,
    torch.exp,
    torch.log,
    torch.maximum,
    torch.minimum,
    torch.neg,
    torch.relu,
    torch.rsqrt,
    torch.sigmoid,
    torch.sin,
    torch.sqrt,
    torch.tanh,
    torch.where,
    F.gelu,
    F.relu,
    F.sigmoid,
    F.silu,
    F.softplus,
    F.tanh,
)


@dataclasses.dataclass(frozen=True)
class _Factor:
    """An operand of the product: a tile ``x[i, k]`` of an argument, or ``x[k, i].T``."""

    tile: ast.expr
    tensor: torch.Tensor
    # Whether the kernel converts the tile to FP32, which holds its every element.
    converted: bool
    # The loops over its rows and columns and, for a batch of matrices, over them.
    rows: str
    columns: str
    batch: str | None
    # Whether the tile has the axis of the batch: ``x[b, i, k]``, not ``x[b.begin, i, k]``.
    batched: bool

    @property
    def rank(self) -> int:
        return 2 + self.batched

    def is_fp32(self) -> bool:
        return self.converted or self.tensor.dtype == torch.float32


@dataclasses.dataclass(frozen=True)
class _Product:
    """The product that a statement adds to a sum."""

    left: ast.expr
    right: ast.expr
    # Its elements are FP32, whatever the type of its operands.
    in_fp32: bool
    # It has the sum for an operand, so that the MMA adds it.
    accumulates: bool
    # The rank that the function takes (``None``: any).
    rank: int | None = None


def _arguments(
    function: Callable[..., object], call: ast.Call
) -> dict[str, ast.expr] | None:
    """What ``call`` gives the parameters of ``function``, but for a None.  None for a call
    that ``function`` would refuse, or with ``*args`` or ``**options``, which may pass
    anything."""
    named = {keyword.arg: keyword.value for keyword in call.keywords}
    if None in named or any(isinstance(arg, ast.Starred) for arg in call.args):
        return None
    try:
        bound = inspect.signature(function).bind(
            *call.args, **cast("dict[str, ast.expr]", named)
        )
    except TypeError:
        return None
    return {
        name: value
        for name, value in bound.arguments.items()
        if not (isinstance(value, ast.Constant) and value.value is None)
    }


def _is_elementwise(function: object) -> bool:
    return any(function is item for item in _ELEMENTWISE)


def _is_name(node: ast.AST | None, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def _uses(node: ast.AST, name: str) -> int:
    return sum(_is_name(child, name) for child in ast.walk(node))


def _tile_loop(scope: _Scope, statement: ast.stmt) -> tuple[ast.Call, list[str]] | None:
    """The call and the names of ``for i, j in hl.tile(...)``."""
    if not (
        isinstance(statement, ast.For)
        and isinstance(call := statement.iter, ast.Call)
        and scope.value(call.func) is hl.tile
        and _arguments(hl.tile, call) is not None
        and len(call.args) == 1
        and not statement.orelse
    ):
        return None
    target = statement.target
    targets = target.elts if isinstance(target, ast.Tuple) else [target]
    names = [name.id for name in targets if isinstance(name, ast.Name)]
    return (call, names) if len(set(names)) == len(targets) else None


def _fixes_the_tiles(call: ast.Call) -> bool:
    """Whether the program supplies a block size of a call of ``hl.tile``: a number, or one
    that it registers."""
    return any(
        keyword.arg == "block_size"
        and not (
            isinstance(keyword.value, ast.Constant) and keyword.value.value is None
        )
        for keyword in call.keywords
    )


def _size(scope: _Scope, extent: tuple[str, int] | int | None) -> object:
    """The number that a resolved extent stands for, None where it is not known."""
    while isinstance(extent, tuple):
        name, axis = extent
        shape = scope.prelude.shapes.get(name)
        if isinstance(shape, str):
            extent = shape, axis
            continue
        sizes = shape if (tensor := scope.argument(name)) is None else tensor.shape
        if sizes is None or not -len(sizes) <= axis < len(sizes):
            return None
        extent = sizes[axis]
    return extent


def _extents(scope: _Scope, call: ast.Call, count: int) -> list[object]:
    """The extents of a loop over the tiles of ``count`` axes."""
    given = call.args[0]
    if isinstance(given, (ast.List, ast.Tuple)):
        return [_size(scope, _resolve_extent(scope.prelude, e)) for e in given.elts]
    whole = _tensor_dimension(given, scope.prelude.tensors)
    if whole is not None and whole[1] is None:
        return [_size(scope, (whole[0], axis)) for axis in range(count)]
    return [_size(scope, _resolve_extent(scope.prelude, given))]


def _factor(
    scope: _Scope, node: ast.expr, tiles: dict[str, ast.expr], used: set[str]
) -> _Factor | None:
    """The operand ``node``, of which a part may have a name (``x_tile = x[i, k]``), which
    is added to ``used``."""
    turned = converted = reverses = False
    while not isinstance(node, ast.Subscript):
        if isinstance(node, ast.Name) and node.id in tiles:
            used.add(node.id)
            node = tiles[node.id]
        elif isinstance(node, ast.Attribute) and node.attr in ("T", "mT"):
            # (``T`` reverses the batch of a tile too.)
            reverses |= node.attr == "T"
            node, turned = node.value, not turned
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "to"
            and len(node.args) == 1
            and not node.keywords
            and scope.value(node.args[0]) is torch.float32
        ):
            node, converted = node.func.value, True
        else:
            return None
    index = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else []
    batch = index.pop(0) if len(index) == 3 else None
    batched = isinstance(batch, ast.Name)
    if isinstance(batch, ast.Attribute) and batch.attr == "begin":
        batch = batch.value
    names = [name.id for name in index if isinstance(name, ast.Name)]
    tensor = scope.argument(node.value.id) if isinstance(node.value, ast.Name) else None
    if (
        tensor is None
        or len(names) != 2
        or len(index) != 2
        or not (batch is None or isinstance(batch, ast.Name))
        or tensor.ndim != 2 + (batch is not None)
        or (reverses and batched)
    ):
        return None
    tile = cast("ast.expr", _ext_copy(node))
    if turned:
        tile = create(ast.Attribute, value=tile, attr="mT", ctx=ast.Load())
        tensor, names = tensor.mT, names[::-1]
    rows, columns = names
    of = batch.id if batch is not None else None
    return _Factor(tile, tensor, converted, rows, columns, of, batched)


def _added_product(
    scope: _Scope,
    statement: ast.stmt,
    total: str,
    tiles: dict[str, ast.expr],
    used: set[str],
) -> _Product | None:
    """The product that ``statement`` adds to ``total``, whose name, if it has one, is
    added to ``used``."""
    value: ast.expr
    if isinstance(statement, ast.AugAssign):
        if not (
            _is_name(statement.target, total) and isinstance(statement.op, ast.Add)
        ):
            return None
        value = statement.value
    else:
        if (binding := name_assignment(statement)) is None or binding[0] != total:
            return None
        value = binding[1]
        if isinstance(value, ast.Call):
            function = scope.value(value.func)
            if function in (torch.addmm, torch.baddbmm):
                if len(value.args) == 3 and not value.keywords:
                    summed, left, right = value.args
                    if _is_name(summed, total):
                        rank = 2 if function is torch.addmm else 3
                        return _Product(
                            left, right, in_fp32=True, accumulates=True, rank=rank
                        )
                return None
            product = _dot(scope, value, total) if function is hl.dot else None
            return product if product is not None and product.accumulates else None
        if not (isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add)):
            return None
        if _is_name(value.left, total):
            value = value.right
        elif _is_name(value.right, total):
            value = value.left
        else:
            return None
    if isinstance(value, ast.Name) and value.id in tiles:
        used.add(value.id)
        value = tiles[value.id]
    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.MatMult):
        return _Product(value.left, value.right, in_fp32=False, accumulates=False)
    if not isinstance(value, ast.Call):
        return None
    function = scope.value(value.func)
    if function in (torch.matmul, torch.mm, torch.bmm):
        if len(value.args) == 2 and not value.keywords:
            rank = 2 if function is torch.mm else 3 if function is torch.bmm else None
            return _Product(*value.args, in_fp32=False, accumulates=False, rank=rank)
        return None
    product = _dot(scope, value, total) if function is hl.dot else None
    return product if product is not None and not product.accumulates else None


def _dot(scope: _Scope, call: ast.Call, total: str) -> _Product | None:
    """An ``hl.dot`` in FP32 that adds to ``total`` or to nothing."""
    given = _arguments(hl.dot, call)
    if (
        given is None
        or not {"mat1", "mat2"} <= given.keys()
        or not scope.is_fp32(given.get("out_dtype"))
        or ("acc" in given and not _is_name(given["acc"], total))
    ):
        return None
    return _Product(
        given["mat1"], given["mat2"], in_fp32=True, accumulates="acc" in given
    )


def _by_elements(
    scope: _Scope, node: ast.AST, axes: list[str], batch: str | None
) -> bool:
    """Whether each element of the value of ``node`` is computed from the elements at its
    place in tiles of ``axes``, one of which may be a ``batch``."""

    def every(*nodes: ast.AST) -> bool:
        return all(_by_elements(scope, part, axes, batch) for part in nodes)

    if isinstance(node, (ast.Constant, ast.Name)):
        return True
    if isinstance(node, ast.UnaryOp):
        return every(node.operand)
    if isinstance(node, ast.BinOp):
        return not isinstance(node.op, ast.MatMult) and every(node.left, node.right)
    if isinstance(node, ast.Subscript):
        index = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        tiles = [item for item in index if isinstance(item, ast.Name)]
        return (
            isinstance(node.value, ast.Name)
            and node.value.id in scope.prelude.tensors
            # (One entry for a whole tile, ``scale[b.begin]``, has no place in the
            # epilogues of the tensor cores.)
            and bool(tiles)
            and all(item.id in axes for item in tiles)
            and all(
                item in tiles
                or (isinstance(item, ast.Constant) and item.value is None)
                # (``b.begin``, the place in the axis of a batch, which they take ahead of
                # the tiles alone: ``scale[b.begin, j]``)
                or (
                    place == 0
                    and isinstance(item, ast.Attribute)
                    and item.attr == "begin"
                    and isinstance(item.value, ast.Name)
                    and item.value.id == batch
                )
                for place, item in enumerate(index)
            )
        )
    if isinstance(node, ast.Attribute):
        return (
            node.attr == "dtype"
            and isinstance(node.value, ast.Name)
            and node.value.id in scope.prelude.tensors
        ) or isinstance(scope.value(node), torch.dtype)
    if not isinstance(node, ast.Call):
        return False
    arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
    if _is_elementwise(scope.value(node.func)):
        return every(*arguments)
    # (``to`` keeps the elements where they are, whatever its arguments.)
    return (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "to"
        and every(node.func.value)
    )


def _is_epilogue(
    scope: _Scope, statement: ast.stmt, axes: list[str], batch: str | None
) -> bool:
    """A statement around the product, which names or stores a value of each element."""
    return (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(target := statement.targets[0], (ast.Name, ast.Subscript))
        and _by_elements(scope, target, axes, batch)
        and _by_elements(scope, statement.value, axes, batch)
    )


def _wants_tensor_cores(a: torch.Tensor, b: torch.Tensor, *, alone: bool) -> bool:
    """Whether the tcgen05 GEMM programs take the product ``a @ b``, and compute it
    faster than plain loops.  ``alone``: each element that is stored depends on that
    element of the product alone, and the kernel leaves its tiles and its steps along K to
    the compiler.  Otherwise these programs have no tile that is wider than the matrix."""
    if a.dtype != b.dtype or not _tcgen05_mma_impl_allowed():
        return False
    m, n, k = a.size(-2), b.size(-1), a.size(-1)
    if m == 1:
        # These programs compute 64 rows. Plain loops share out K instead: BF16
        # 1 x 4096 x 512 takes 4.6 us on GB300, and 5.9 us on the tensor cores.
        return False
    tf32 = a.dtype == torch.float32
    narrow = 1 < n < tcgen05_min_n(a.dtype, tf32=tf32)
    if narrow and not (alone and a.ndim == 2):
        return False
    support = mma_support.get_cute_mma_support()
    if tf32:
        supported = (
            support.tcgen05_tf32
            and mma_support.cute_fp32_dot_uses_tf32()
            and (
                # (A thread of a plain loop loads a line of a for each element of K.)
                a.stride(-1) != 1
                or _tf32_program_is_faster(
                    m, n, k, copies=not all(map(_tensor_tma_aligned, (a, b)))
                )
            )
        )
    else:
        supported = (
            support.tcgen05_f16bf16
            and a.dtype in (torch.float16, torch.bfloat16)
            # (The programs compute 64 rows and 8 columns in any case. A thread of a
            # plain loop adds up K alone, and one element after another if it is no
            # multiple of 16: 64 x 6 takes 2.6 us for K = 256, and 3.6 on the tensor
            # cores; 32.3 and 4.4 for 8192; 168 x 5 takes 19.0 and 5.0 for 222.)
            and (not narrow or k >= (100 if k % 16 != 0 else 512))
        )
    return supported and not tcgen05_shape_rejected(
        m,
        n,
        k,
        a.dtype,
        tf32=tf32,
        small_n_supported=narrow,
        batch=a.size(0) if a.ndim == 3 else None,
    )


def _named_values(
    statements: list[ast.stmt], taken: set[str]
) -> dict[str, ast.expr] | None:
    """What each of ``statements`` gives a name, once and before it is used.  ``taken`` are
    the names that stand for something else."""
    values: dict[str, ast.expr] = {}
    used: set[str] = set()
    for statement in statements:
        if (binding := name_assignment(statement)) is None:
            return None
        name, value = binding
        used |= {node.id for node in ast.walk(value) if isinstance(node, ast.Name)}
        if name in taken or name in values or name in used:
            return None
        values[name] = value
    return values


def write_product_for_the_mma(host: HostFunction) -> bool:
    """Rewrite a kernel with one plain product (the module docstring): it starts an FP32
    sum at zero, adds the product of each tile along K, and computes each element that it
    stores from that element of the sum.

    ``acc + x[i, k] @ w[k, j]`` of 16-bit tensors rounds the product of every tile to 16
    bits, and how often that is depends on the size of the tile.  The MMA adds in FP32.
    (A loop whose tile the kernel fixes says itself how often it rounds, and stays.)"""
    if not CompileEnvironment.current().settings.static_shapes:
        return False
    local_names = _bound_names(host)
    prelude = _host_prelude(
        host,
        local_names,
        allow_block_size_registration=True,
        allow_tunable_registration=True,
    )
    roots = [statement for statement in host.body if isinstance(statement, ast.For)]
    if prelude is None or len(roots) != 1:
        return False
    scope = _Scope(host, prelude, local_names)
    (root,) = roots
    loops = [statement for statement in root.body if isinstance(statement, ast.For)]
    if (
        len(loops) != 1
        or (outer := _tile_loop(scope, root)) is None
        or (inner := _tile_loop(scope, loop := loops[0])) is None
    ):
        return False
    *named, update = loop.body
    summed = update.target if isinstance(update, ast.AugAssign) else None
    if (binding := name_assignment(update)) is not None:
        total = binding[0]
    elif isinstance(summed, ast.Name):
        total = summed.id
    else:
        return False
    position = root.body.index(loop)
    before, after = root.body[:position], root.body[position + 1 :]
    starts = [statement for statement in before if _uses(statement, total)]
    if (
        len(starts) != 1
        or (binding := name_assignment(starts[0])) is None
        or not isinstance(zeros := binding[1], ast.Call)
        or scope.value(zeros.func) is not hl.zeros
        or (sum_of := _arguments(hl.zeros, zeros)) is None
        or not scope.is_fp32(sum_of.get("dtype"))
    ):
        return False
    around = [*(item for item in before if item is not starts[0]), *after]
    taken = {total, *outer[1], *inner[1], *host.params.arguments}
    tiles = _named_values(named, taken | prelude.tensors | prelude.metadata)
    if tiles is None or any(
        _uses(value, total) or any(_uses(statement, name) for statement in around)
        for name, value in tiles.items()
    ):
        return False
    used: set[str] = set()
    if (product := _added_product(scope, update, total, tiles, used)) is None:
        return False
    a = _factor(scope, product.left, tiles, used)
    b = _factor(scope, product.right, tiles, used)
    if (
        a is None
        or b is None
        or not (product.in_fp32 or a.is_fp32() == b.is_fp32())
        or not (product.rank is None or a.rank == b.rank == product.rank)
        # (The program itself says how often it rounds such a sum.)
        or (_fixes_the_tiles(inner[0]) and not (product.in_fp32 or a.is_fp32()))
        # (A statement that the product does not use may do anything.)
        or used != set(tiles)
        or not all(_is_epilogue(scope, item, outer[1], a.batch) for item in around)
    ):
        return False

    # The tiles cover the matrices.
    axes = [a.rows, b.columns] if a.batch is None else [a.batch, a.rows, b.columns]
    sizes = dict(zip(outer[1], _extents(scope, outer[0], len(outer[1])), strict=False))
    sizes.update(zip(inner[1], _extents(scope, inner[0], 1), strict=False))
    shape = sum_of.get("shape")
    if (
        (a.batch, a.batched) != (b.batch, b.batched)
        or not isinstance(shape, (ast.List, ast.Tuple))
        # The sum has the shape of the product, which is not broadcast to it.
        or [axis.id if isinstance(axis, ast.Name) else None for axis in shape.elts]
        != (axes if a.batched else axes[-2:])
        or len({*axes, a.columns}) != len(axes) + 1
        or [a.columns] != inner[1]
        or b.rows != a.columns
        or sorted(outer[1]) != sorted(axes)
        or [sizes.get(axis) for axis in (*axes[:-1], a.columns)] != list(a.tensor.shape)
        or [sizes.get(axis) for axis in (*axes[:-2], b.rows, b.columns)]
        != list(b.tensor.shape)
    ):
        return False

    in_order = outer[1] == axes
    has_the_form = in_order and product.accumulates and not (a.converted or b.converted)
    dot = _global_reference(hl.dot, host, local_names)
    # (Each element is stored once, and the statements around the product load nothing.)
    stores = [
        isinstance(node.ctx, ast.Store)
        for item in around
        for node in ast.walk(item)
        if isinstance(node, ast.Subscript)
    ]
    alone = stores == [True] and not any(
        _fixes_the_tiles(call) for call in (outer[0], inner[0])
    )
    if (
        has_the_form
        or dot is None
        or not _wants_tensor_cores(a.tensor, b.tensor, alone=alone)
    ):
        return False
    if not in_order:
        extents, target = outer[0].args[0], root.target
        if outer[0].keywords or not isinstance(extents, (ast.List, ast.Tuple)):
            return False
        assert isinstance(target, ast.Tuple)
        order = [outer[1].index(axis) for axis in axes]
        extents.elts = [extents.elts[position] for position in order]
        target.elts = [target.elts[position] for position in order]
    assert isinstance(update, ExtendedAST)
    with update:
        if isinstance(update, ast.AugAssign):
            warning(exc.TiledKMatmulAccumulationWarning)
        summed = create(ast.Name, id=total, ctx=ast.Load())
        loop.body = [
            create(
                ast.Assign,
                targets=[create(ast.Name, id=total, ctx=ast.Store())],
                value=create(
                    ast.Call,
                    func=dot,
                    args=[a.tile, b.tile],
                    keywords=[create(ast.keyword, arg="acc", value=summed)],
                ),
                type_comment=None,
            )
        ]
    return True
