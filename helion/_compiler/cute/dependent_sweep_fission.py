"""Give the sweep behind a full-slice reduction a launch of its own.

A kernel whose one tile loop reduces a full slice of its operands and then
stores a full-slice result that needs the reduction::

    for tile_c in hl.tile(channels):
        x = a[:, tile_c]
        total = torch.sum(x, dim=0)
        sums[tile_c] = total
        out[:, tile_c] = x - total

is lowered as two sweeps of each block: one that reduces and one that stores.
Both walk the slice from the blocks of the tile, so a block of ``out`` is a
few columns wide and as long as the tensor: where the slice is the outer
dimension of a row-major ``out``, every element a thread stores lies on a
cache line of its own, which the blocks of the neighbouring columns store to
as well.  With few columns the grid cannot be made of line-wide blocks
either: there are fewer of those than the device has SMs.

The store sweep only needs the reduction's result per column.  This pass
therefore distributes the loop over two roots with a barrier between them::

    for tile_c in hl.tile(channels):
        x = a[:, tile_c]
        total = torch.sum(x, dim=0)
        sums[tile_c] = total
    hl.barrier()
    for tile_r, tile_k in hl.tile([out.size(0), channels]):
        x = a[tile_r, tile_k]
        total = sums[tile_k]
        out[tile_r, tile_k] = x - total

The second root is a pointwise loop over the rows and the columns, which the
backend tiles, and searches, like any other.  A reduction that the loop does
not store in its own dtype goes through a scratch vector.

The rewrite is the kernel's own statements: the first root keeps those that
its stores need, as written; the second root holds the statements that the
slice stores need, each one elementwise in the rows and the columns (the
proof below admits nothing else), with the tile of the rows in place of the
slice and a load in place of each reduction.  The elements of a column are
the same function of the same loads as before, and the value a column reads
back is the one its block stored.

It applies under ``cute_region_fission`` to a loop that

* has one tile and straight-line assignments and stores,
* stores only tensors that the kernel allocates and never loads them,
* stores a slice whose value needs a reduction of the slice, with the slice
  as the outer dimension of the stored tensor, and
* has so few columns that line-wide blocks of them would not give every SM
  of the device a block (``_starved``), and
* has a slice longer than the threads of one block (``_long``).

The last two conditions tell this loop from the ones that are better off
as written.  A loop over many columns has blocks of whole lines, and its
second sweep reads what the first one left in its SM's cache.  A loop whose
slice one block's threads take in a single trip has no walk to shorten, and
a second launch costs it more than it saves (on a GB300, 116 bf16 columns:
7.6 and 39 us as written against 6.5 and 22 us as two roots at 4096 and
25088 rows, and 2.8 against 3.5 us at 1024).
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import inspect
import logging
import textwrap
from typing import TYPE_CHECKING
from typing import cast

import torch

from ... import exc
from ... import language as hl
from ... import runtime
from ...language.constexpr import ConstExpr
from ..ast_extension import ExtendedAST
from ..ast_extension import create
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..host_tensor_aliases import resolve_stable_tensor_aliases
from ..kernel_compiler import KernelCompiler
from ..type_info import IterType
from ..type_info import LiteralType
from ..type_info import NumericType
from ..type_info import TensorType
from ..type_info import TileIndexType
from ..variable_origin import ArgumentOrigin
from .materialized_fission import _clone_untyped
from .materialized_fission import create_fission_analysis_env
from .materialized_fission import fresh_local_name
from .promote_output_axis import _FRESH_FACTORIES
from .promote_output_axis import _fresh_tensors
from .thread_budget import MAX_THREADS_PER_BLOCK

if TYPE_CHECKING:
    from typing import Any

    from ...runtime.kernel import Kernel
    from ..compile_environment import CompileEnvironment
    from ..host_function import HostFunction
    from ..type_info import TypeInfo

log = logging.getLogger(__name__)

_CACHE_LINE_BYTES = 64

# Elementwise in every dimension of their tensor operands.
_POINTWISE_CALLS = (
    torch.abs,
    torch.add,
    torch.addcdiv,
    torch.addcmul,
    torch.ceil,
    torch.clamp,
    torch.cos,
    torch.div,
    torch.eq,
    torch.erf,
    torch.exp,
    torch.expm1,
    torch.floor,
    torch.fmax,
    torch.fmin,
    torch.ge,
    torch.gt,
    torch.le,
    torch.log,
    torch.log1p,
    torch.logical_and,
    torch.logical_not,
    torch.logical_or,
    torch.lt,
    torch.maximum,
    torch.minimum,
    torch.mul,
    torch.ne,
    torch.neg,
    torch.reciprocal,
    torch.relu,
    torch.remainder,
    torch.rsqrt,
    torch.sigmoid,
    torch.sign,
    torch.sin,
    torch.sqrt,
    torch.square,
    torch.sub,
    torch.tanh,
    torch.where,
)
_POINTWISE_METHODS = frozenset(
    (
        "abs",
        "bfloat16",
        "double",
        "exp",
        "float",
        "half",
        "log",
        "neg",
        "relu",
        "rsqrt",
        "sigmoid",
        "sqrt",
        "square",
        "tanh",
        "to",
    )
)
_REDUCTION_CALLS = (torch.sum, torch.amax, torch.amin, torch.mean)
_REDUCTION_METHODS = frozenset(("sum", "amax", "amin", "mean"))
_METADATA_METHODS = frozenset(("size", "dim"))
_BINARY_OPERATORS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
)
_UNARY_OPERATORS = (ast.USub, ast.UAdd, ast.Invert)
_COMPARISONS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
_EXPRESSIONS = (
    ast.Name,
    ast.Constant,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Tuple,
    ast.List,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.Call,
    ast.keyword,
    ast.expr_context,
    ast.operator,
    ast.unaryop,
    ast.cmpop,
)
_MISSING = object()


class _Decline(Exception):
    """The loop is outside what the rewrite is proven for."""


def _require(condition: object, reason: str) -> None:
    if not condition:
        raise _Decline(reason)


@dataclasses.dataclass(frozen=True)
class DependentSweepFissionPlan:
    """The host body that replaces a loop with a dependent slice sweep."""

    root_index: int
    source_root_key: str
    replacement_body: tuple[ast.stmt, ...]


@dataclasses.dataclass(frozen=True)
class _Definition:
    """One ``name = value`` of the loop body."""

    position: int
    name: str
    has_rows: bool
    # The value reads the slice: a row-shaped operand, or a definition that
    # has the rows.  With ``has_rows`` false, the value is a reduction of it.
    reads_rows: bool
    per_column: bool
    dtype: torch.dtype | None
    uses: frozenset[int]


@dataclasses.dataclass(frozen=True)
class _Store:
    """One ``tensor[...] = value`` of the loop body."""

    position: int
    tensor: str
    # Where the full slice stands in the subscript; None for ``tensor[tile]``.
    rows_position: int | None
    uses: frozenset[int]


def _full_slice(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Slice)
        and node.lower is None
        and node.upper is None
        and node.step is None
    )


def _index_elements(node: ast.AST) -> list[ast.expr]:
    if isinstance(node, ast.Tuple):
        return list(node.elts)
    return [cast("ast.expr", node)]


def _global_value(
    node: ast.AST, globals_: dict[str, object], locals_: set[str]
) -> object:
    """What a name, or an attribute of ``torch`` or ``helion.language``, is."""
    if isinstance(node, ast.Name):
        return _MISSING if node.id in locals_ else globals_.get(node.id, _MISSING)
    if isinstance(node, ast.Attribute):
        parent = _global_value(node.value, globals_, locals_)
        if parent is torch or parent is hl:
            return getattr(parent, node.attr, _MISSING)
    return _MISSING


def _is_one_of(
    value: object, functions: tuple[object, ...] | frozenset[object]
) -> bool:
    return any(value is function for function in functions)


def _bound_names(function: ast.FunctionDef) -> set[str]:
    names = {argument.arg for argument in function.args.args}
    names.update(
        node.id
        for node in ast.walk(function)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    )
    return names


def _local_receiver(node: ast.AST, locals_: set[str]) -> bool:
    """Whether a method's receiver is a value of the kernel: a local, a part
    of one, or an expression (whose own names and calls the caller checks);
    not a global, whose method could be any Python."""
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return not isinstance(node, ast.Name) or node.id in locals_


def _candidate_source(function: ast.FunctionDef, globals_: dict[str, object]) -> bool:
    """The syntax of a candidate, read before anything is traced.

    The typed proof traces the kernel once more, so this admits only source
    whose evaluation runs no Python of the user's: assignments of ``torch``
    and ``helion.language`` calls that the proof knows, in a prelude, one
    loop over one tile and a return.
    """
    arguments = function.args
    if (
        arguments.posonlyargs
        or arguments.kwonlyargs
        or arguments.vararg is not None
        or arguments.kwarg is not None
    ):
        return False
    body = [
        statement
        for statement in function.body
        if not (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
        )
    ]
    roots = [statement for statement in body if isinstance(statement, ast.For)]
    if (
        len(roots) != 1
        or len(body) < 2
        or not isinstance(body[-1], ast.Return)
        or body[-2] is not roots[0]
    ):
        return False
    root = roots[0]
    if not (
        isinstance(root.target, ast.Name)
        and not root.orelse
        and isinstance(root.iter, ast.Call)
        and len(root.iter.args) == 1
        and not root.iter.keywords
        and not isinstance(root.iter.args[0], (ast.List, ast.Tuple))
    ):
        return False
    locals_ = _bound_names(function)
    if not _is_one_of(_global_value(root.iter.func, globals_, locals_), (hl.tile,)):
        return False
    statements = [*body[: body.index(root)], *root.body]
    if not all(
        isinstance(statement, ast.Assign) and len(statement.targets) == 1
        for statement in statements
    ):
        return False
    if not any(
        isinstance(statement, ast.Assign)
        and isinstance(statement.targets[0], ast.Subscript)
        and any(map(_full_slice, _index_elements(statement.targets[0].slice)))
        for statement in root.body
    ):
        return False
    known_calls = (
        *_POINTWISE_CALLS,
        *_REDUCTION_CALLS,
        *_FRESH_FACTORIES,
        hl.load,
        hl.arange,
    )
    known_methods = _POINTWISE_METHODS | _REDUCTION_METHODS | _METADATA_METHODS
    # (the tile's extent as well: the typed proof evaluates it again)
    for statement in (*statements, body[-1], root.iter.args[0]):
        for node in ast.walk(statement):
            if isinstance(node, (ast.Assign, ast.Return)):
                continue
            if not isinstance(node, _EXPRESSIONS):
                return False
            if isinstance(node, ast.keyword) and node.arg in (None, "out"):
                return False
            if isinstance(node, ast.Name) and node.id not in locals_:
                # A global: the two modules, or a plain constant.
                value = globals_.get(node.id, _MISSING)
                if not (
                    value is torch
                    or value is hl
                    or type(value) in (int, float, bool, torch.dtype)
                ):
                    return False
            if not isinstance(node, ast.Call):
                continue
            callee = _global_value(node.func, globals_, locals_)
            if _is_one_of(callee, known_calls):
                continue
            if not (
                callee is _MISSING
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in known_methods
                and _local_receiver(node.func.value, locals_)
            ):
                return False
    return True


def _starved(columns: int, itemsize: int, num_sm: int) -> bool:
    """Whether blocks of whole cache lines of ``columns`` leave SMs idle.

    A block of the fused loop is a run of columns, as long as the slice.  It
    stores whole lines only when it is a line wide, and such blocks are
    ``ceil(columns * itemsize / 64)``.  With fewer of them than SMs, the
    fused loop either leaves SMs without a block or shares every line it
    stores between blocks.
    """
    line_blocks = -(-columns * itemsize // _CACHE_LINE_BYTES)
    return line_blocks < num_sm


def _long(rows: object) -> bool:
    """Whether a slice is longer than one block's threads.

    Up to that length the fused loop gives every row of a block a thread,
    and each of its two sweeps is one trip.
    """
    return type(rows) is int and rows > MAX_THREADS_PER_BLOCK


def _device_num_sm(env: CompileEnvironment) -> int | None:
    """The SM count of the kernel's device, or None where the device has
    none to report (a CPU bind)."""
    try:
        return runtime.get_num_sm(env.device)
    except (AssertionError, NotImplementedError):
        return None


class _Proof:
    def __init__(self, host: HostFunction, env: CompileEnvironment) -> None:
        self.host = host
        self.env = env
        roots = [
            (index, statement)
            for index, statement in enumerate(host.body)
            if isinstance(statement, ast.For)
        ]
        _require(len(roots) == 1, "one loop")
        self.root_index, root = roots[0]
        assert isinstance(root, ExtendedAST)
        self.root = root
        assert isinstance(root.target, ast.Name)
        self.tile = root.target.id
        iterator = cast("ExtendedAST", root.iter)._type_info
        _require(
            isinstance(iterator, IterType)
            and isinstance(iterator.inner, TileIndexType),
            "one tile",
        )
        assert isinstance(iterator, IterType)
        assert isinstance(iterator.inner, TileIndexType)
        self.tile_block = iterator.inner.block_id
        assert isinstance(root.iter, ast.Call)
        extent = cast("ExtendedAST", root.iter.args[0])._type_info
        _require(
            isinstance(extent, LiteralType) and type(extent.value) is int,
            "a static count of columns",
        )
        assert isinstance(extent, LiteralType)
        self.columns = cast("int", extent.value)
        self.rows_block: int | None = None
        self.locals = {
            node.id
            for statement in host.body
            for node in ast.walk(statement)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        } | set(host.params.arguments)
        self.globals = host.fn.__globals__
        # Host tensors by name: the arguments, and what the prelude allocates.
        self.tensors: dict[str, torch.Tensor] = {
            name: value
            for name, value in host.params.arguments.items()
            if isinstance(value, torch.Tensor)
        }
        self.fresh: set[str] = set()
        self.scalars: set[str] = {
            name
            for name, value in host.params.arguments.items()
            if not isinstance(value, torch.Tensor)
        }
        self._prelude()
        self.definitions: dict[int, _Definition] = {}
        self.stores: list[_Store] = []
        self.loaded: set[str] = set()
        self._body()
        # Names of the second root, set by ``plan``.
        self.rows = ""
        self.columns_tile = ""

    # The typed facts.

    def _axes(self, type_info: TypeInfo | None) -> tuple[str, ...]:
        """Each dimension of a tensor as the rows, the tile's columns or one."""
        _require(isinstance(type_info, TensorType), "a tensor value")
        assert isinstance(type_info, TensorType)
        axes = []
        for size in type_info.fake_value.shape:
            if not isinstance(size, torch.SymInt):
                _require(size == 1, "a dimension that is no tile and no slice")
                axes.append("1")
                continue
            block_id = self.env.get_block_id(size)
            _require(block_id is not None, "a dimension that is no tile and no slice")
            assert block_id is not None
            if block_id == self.tile_block:
                axes.append("columns")
                continue
            _require(self.env.block_sizes[block_id].reduction, "another tile")
            if self.rows_block is None:
                self.rows_block = block_id
            _require(block_id == self.rows_block, "two slices")
            axes.append("rows")
        return tuple(axes)

    def _scalar(self, type_info: TypeInfo | None) -> bool:
        """A host value that names neither the tile nor the slice."""
        if isinstance(type_info, LiteralType):
            return type(type_info.value) in (int, float, bool, torch.dtype)
        if not isinstance(type_info, NumericType):
            return False
        symbols = type_info.value._sympy_().free_symbols
        return not any(info.var._sympy_() in symbols for info in self.env.block_sizes)

    def _slice_block(self, size: object) -> bool:
        """Whether a dimension is a full slice: the loop's one slice."""
        if not isinstance(size, torch.SymInt):
            return False
        block_id = self.env.get_block_id(size)
        if (
            block_id is None
            or block_id == self.tile_block
            or not self.env.block_sizes[block_id].reduction
        ):
            return False
        if self.rows_block is None:
            self.rows_block = block_id
        _require(block_id == self.rows_block, "two slices")
        return True

    def _has_rows(self, node: ast.AST) -> bool:
        """Whether an expression is shaped by the slice, or names its length."""
        type_info = getattr(node, "_type_info", None)
        if isinstance(type_info, TensorType):
            return any([self._slice_block(n) for n in type_info.fake_value.shape])
        if isinstance(type_info, NumericType):
            symbols = type_info.value._sympy_().free_symbols
            return any(
                info.reduction and info.var._sympy_() in symbols
                for info in self.env.block_sizes
            )
        return False

    # The scan.

    def _prelude(self) -> None:
        fresh = _fresh_tensors(self.host)
        bound: set[str] = set()
        for statement in self.host.body[: self.root_index]:
            if isinstance(statement, ast.Expr):
                continue
            assert isinstance(statement, ast.Assign)
            target = statement.targets[0]
            names = [node.id for node in ast.walk(target) if isinstance(node, ast.Name)]
            _require(
                isinstance(target, (ast.Name, ast.Tuple, ast.List))
                and not any(name in bound or name in self.tensors for name in names)
                and not any(name in self.scalars for name in names),
                "a prelude that binds a name once",
            )
            bound.update(names)
            type_info = cast("ExtendedAST", statement.value)._type_info
            if not isinstance(type_info, TensorType):
                self.scalars.update(names)
                continue
            # Only an allocation of the kernel's own is a tensor of the loop:
            # a view made on the host could alias another name's storage.
            _require(
                isinstance(target, ast.Name)
                and isinstance(statement.value, ast.Call)
                and _is_one_of(
                    _global_value(statement.value.func, self.globals, self.locals),
                    _FRESH_FACTORIES,
                )
                and type_info.proxy() in fresh,
                "a host tensor that is no fresh allocation",
            )
            assert isinstance(target, ast.Name)
            self.tensors[target.id] = type_info.fake_value
            self.fresh.add(target.id)

    def _body(self) -> None:
        current: dict[str, int] = {}
        for position, statement in enumerate(self.root.body):
            assert isinstance(statement, ast.Assign)
            target = statement.targets[0]
            value = statement.value
            uses = frozenset(
                current[node.id]
                for node in ast.walk(value)
                if isinstance(node, ast.Name) and node.id in current
            )
            for node in ast.walk(value):
                if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                    if node.value.id in self.tensors:
                        self.loaded.add(node.value.id)
                elif (
                    isinstance(node, ast.Call)
                    and _global_value(node.func, self.globals, self.locals) is hl.load
                ):
                    _require(
                        node.args and isinstance(node.args[0], ast.Name),
                        "a load of a named tensor",
                    )
                    self.loaded.add(cast("ast.Name", node.args[0]).id)
            if isinstance(target, ast.Subscript):
                _require(
                    isinstance(target.value, ast.Name)
                    and target.value.id in self.fresh,
                    "a store to a tensor the kernel does not allocate",
                )
                assert isinstance(target.value, ast.Name)
                elements = _index_elements(target.slice)
                slices = [i for i, e in enumerate(elements) if _full_slice(e)]
                tiles = [
                    i
                    for i, e in enumerate(elements)
                    if isinstance(e, ast.Name) and e.id == self.tile
                ]
                _require(
                    len(tiles) == 1
                    and len(slices) <= 1
                    and len(slices) + 1 == len(elements)
                    and len(elements) == self.tensors[target.value.id].ndim,
                    "a store of the tile, or of the tile and one slice",
                )
                self.stores.append(
                    _Store(position, target.value.id, next(iter(slices), None), uses)
                )
                # (the slice of a value that no definition holds)
                for node in ast.walk(value):
                    self._has_rows(node)
                continue
            _require(
                isinstance(target, ast.Name)
                and target.id != self.tile
                and target.id not in self.tensors
                and target.id not in self.scalars,
                "an assignment to a name of the loop",
            )
            assert isinstance(target, ast.Name)
            type_info = cast("ExtendedAST", value)._type_info
            if isinstance(type_info, TensorType):
                axes = self._axes(type_info)
                dtype = type_info.fake_value.dtype
            else:
                _require(self._scalar(type_info), "a value of the loop")
                axes, dtype = (), None
            reads_rows = any(self.definitions[use].has_rows for use in uses) or any(
                self._has_rows(node) for node in ast.walk(value)
            )
            self.definitions[position] = _Definition(
                position=position,
                name=target.id,
                has_rows="rows" in axes,
                reads_rows=reads_rows,
                per_column=axes == ("columns",),
                dtype=dtype,
                uses=uses,
            )
            current[target.id] = position

    # The statements of the second root.

    def _untyped(self, node: ast.AST, **changes: object) -> ast.AST:
        """A copy of ``node`` without types, with ``changes`` for its fields."""
        fields = {
            key: changes[key] if key in changes else _clone_untyped_field(value)
            for key, value in ast.iter_fields(node)
        }
        if isinstance(node, ExtendedAST):
            return _clone_untyped(cast("ast.AST", node.new(fields)))
        result = copy.copy(node)
        for key, value in fields.items():
            setattr(result, key, value)
        return result

    def _memory_index(
        self, elements: list[ast.expr], *, values: bool
    ) -> list[ast.expr]:
        """The subscript of a host tensor with the rows' tile for the slice."""
        result: list[ast.expr] = []
        slices = 0
        for element in elements:
            if _full_slice(element):
                slices += 1
                result.append(create(ast.Name, id=self.rows, ctx=ast.Load()))
            elif isinstance(element, ast.Name) and element.id == self.tile:
                result.append(create(ast.Name, id=self.columns_tile, ctx=ast.Load()))
            else:
                _require(values, "a subscript of tiles and slices")
                result.append(self._value(element))
        _require(slices <= 1, "one slice in a subscript")
        return result

    def _tensor(self, node: ast.AST) -> str:
        _require(
            isinstance(node, ast.Name)
            and node.id in self.tensors
            and node.id not in {store.tensor for store in self.stores},
            "a load of an input",
        )
        assert isinstance(node, ast.Name)
        return node.id

    def _value(self, node: ast.AST) -> ast.expr:
        """``node`` for the second root, if it is elementwise in the rows and
        the columns: the tile of the rows for a slice of a host tensor and for
        ``hl.arange`` over the slice, and the second root's tile for the tile.
        """
        type_info = cast("ExtendedAST", node)._type_info
        if isinstance(node, ast.Constant):
            _require(type(node.value) in (int, float, bool), "a numeric constant")
            return cast("ast.expr", _clone_untyped(node))
        if isinstance(node, ast.Name):
            # A definition of the loop (the closure of the statements holds
            # it) or a host scalar. The tile and the host tensors only stand
            # where the cases below read them.
            _require(
                isinstance(node.ctx, ast.Load)
                and node.id != self.tile
                and node.id not in self.tensors
                and (
                    any(d.name == node.id for d in self.definitions.values())
                    or (node.id in self.scalars and self._scalar(type_info))
                ),
                "a name the loop defines",
            )
            return cast("ast.expr", _clone_untyped(node))
        if isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == self.tile
                and node.attr == "index"
            ):
                return cast("ast.expr", expr_from_string(f"{self.columns_tile}.index"))
            _require(
                isinstance(type_info, LiteralType)
                and isinstance(type_info.value, torch.dtype),
                "an attribute that is no dtype",
            )
            return cast("ast.expr", _clone_untyped(node))
        # Past the names: every value is a tensor over the rows, the columns
        # and ones, or a host scalar.
        if isinstance(type_info, TensorType):
            self._axes(type_info)
        else:
            _require(self._scalar(type_info), "a value over the rows and columns")
        if isinstance(node, ast.UnaryOp):
            _require(isinstance(node.op, _UNARY_OPERATORS), "an elementwise operator")
            return cast(
                "ast.expr", self._untyped(node, operand=self._value(node.operand))
            )
        if isinstance(node, ast.BinOp):
            _require(isinstance(node.op, _BINARY_OPERATORS), "an elementwise operator")
            return cast(
                "ast.expr",
                self._untyped(
                    node, left=self._value(node.left), right=self._value(node.right)
                ),
            )
        if isinstance(node, ast.Compare):
            _require(
                len(node.ops) == 1 and isinstance(node.ops[0], _COMPARISONS),
                "one comparison",
            )
            return cast(
                "ast.expr",
                self._untyped(
                    node,
                    left=self._value(node.left),
                    comparators=[self._value(node.comparators[0])],
                ),
            )
        if isinstance(node, ast.Subscript):
            elements = _index_elements(node.slice)
            if isinstance(node.value, ast.Name) and node.value.id in self.tensors:
                self._tensor(node.value)
                index = self._memory_index(elements, values=False)
                return cast(
                    "ast.expr",
                    self._untyped(
                        node,
                        slice=create(ast.Tuple, elts=index, ctx=ast.Load())
                        if isinstance(node.slice, ast.Tuple)
                        else index[0],
                    ),
                )
            # A view of a value: its dimensions as they are, and new ones.
            _require(
                all(
                    _full_slice(element)
                    or (isinstance(element, ast.Constant) and element.value is None)
                    for element in elements
                ),
                "a view that keeps every element",
            )
            return cast("ast.expr", self._untyped(node, value=self._value(node.value)))
        _require(isinstance(node, ast.Call), "an elementwise expression")
        assert isinstance(node, ast.Call)
        callee = _global_value(node.func, self.globals, self.locals)
        if callee is hl.arange:
            # The positions along the slice: the indices of the rows' tile.
            _require(
                isinstance(type_info, TensorType)
                and self._axes(type_info) == ("rows",)
                and not node.keywords
                and len(node.args) == 1,
                "hl.arange over the slice",
            )
            return cast("ast.expr", expr_from_string(f"{self.rows}.index"))
        if callee is hl.load:
            _require(
                len(node.args) == 2
                and isinstance(node.args[1], (ast.List, ast.Tuple))
                and all(keyword.arg == "extra_mask" for keyword in node.keywords),
                "hl.load of a tensor and its indices",
            )
            self._tensor(node.args[0])
            indices = cast("ast.List", node.args[1])
            return cast(
                "ast.expr",
                self._untyped(
                    node,
                    args=[
                        _clone_untyped(node.args[0]),
                        self._untyped(
                            indices,
                            elts=self._memory_index(list(indices.elts), values=True),
                        ),
                    ],
                    keywords=[
                        self._untyped(keyword, value=self._value(keyword.value))
                        for keyword in node.keywords
                    ],
                ),
            )
        if _is_one_of(callee, _POINTWISE_CALLS):
            _require(
                callee is not torch.where or len(node.args) == 3,
                "torch.where of a condition and two values",
            )
            return cast(
                "ast.expr",
                self._untyped(
                    node,
                    args=[self._value(argument) for argument in node.args],
                    keywords=[
                        self._untyped(keyword, value=self._value(keyword.value))
                        for keyword in node.keywords
                    ],
                ),
            )
        _require(
            callee is _MISSING
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _POINTWISE_METHODS
            and not node.keywords,
            "an elementwise call",
        )
        assert isinstance(node.func, ast.Attribute)
        return cast(
            "ast.expr",
            self._untyped(
                node,
                func=self._untyped(node.func, value=self._value(node.func.value)),
                args=[self._value(argument) for argument in node.args],
            ),
        )

    # The plan.

    def plan(self) -> DependentSweepFissionPlan:
        host, root = self.host, self.root
        tail = host.body[self.root_index + 1 :]
        _require(len(tail) == 1 and isinstance(tail[0], ast.Return), "a return")
        stored = [store.tensor for store in self.stores]
        _require(
            len(set(stored)) == len(stored) and not self.loaded & set(stored),
            "tensors stored once and never loaded",
        )
        sweeps = [store for store in self.stores if store.rows_position is not None]
        _require(sweeps, "a store of a slice")
        _require(
            all(store.rows_position == 0 for store in sweeps)
            and all(self.tensors[store.tensor].ndim == 2 for store in sweeps),
            "the slice as the outer dimension of a matrix",
        )
        _require(self.rows_block is not None, "a slice in the stored value")
        assert self.rows_block is not None
        rows = self.env.block_sizes[self.rows_block].size
        _require(_long(rows), "a slice that one block's threads take in one trip")
        # The second root tiles the rows of the slice once for every slice
        # store: each stored tensor is as long as the slice the values read
        # (a store of a value without rows, a constant or a column value,
        # does not say so by its type).
        _require(
            all(
                type(length := self.tensors[store.tensor].shape[0]) is int
                and length == rows
                for store in sweeps
            ),
            "a slice store of another length than the slice",
        )
        num_sm = _device_num_sm(self.env)
        _require(
            num_sm is not None
            and all(
                _starved(
                    self.columns, self.tensors[store.tensor].element_size(), num_sm
                )
                for store in sweeps
            ),
            "too few columns for a grid of line-wide blocks",
        )
        # What the slice stores need: the statements over the rows, the
        # column values they are made of, and the reductions, which the
        # second root loads.
        sweep: set[int] = set()
        reductions: set[int] = set()
        pending = [use for store in sweeps for use in store.uses]
        while pending:
            position = pending.pop()
            if position in sweep or position in reductions:
                continue
            definition = self.definitions[position]
            if definition.reads_rows and not definition.has_rows:
                reductions.add(position)
                continue
            sweep.add(position)
            pending.extend(definition.uses)
        _require(reductions, "a slice store that needs a reduction of the slice")
        _require(
            all(self.definitions[position].per_column for position in reductions),
            "a reduction with one value per column",
        )
        used = set(self.locals) | set(self.globals)
        self.rows = fresh_local_name(used, "_helion_sweep_rows")
        self.columns_tile = fresh_local_name(used, f"_helion_sweep_{self.tile}")
        # Where each reduction is read back from: the tensor that the loop
        # stores it to as it is, else a scratch vector.
        sources: dict[int, str] = {}
        allocations: list[ast.stmt] = []
        scratch_stores: dict[int, ast.stmt] = {}
        with root:
            for position in sorted(reductions):
                definition = self.definitions[position]
                source = self._stored_as_is(definition)
                if source is None:
                    source = fresh_local_name(used, f"_helion_sweep_{definition.name}")
                    allocations.append(self._allocation(source, definition, sweeps[0]))
                    scratch_stores[position] = statement_from_string(
                        f"{source}[{self.tile}] = {definition.name}"
                    )
                sources[position] = source
            second: list[ast.stmt] = []
            for position, statement in enumerate(root.body):
                assert isinstance(statement, ast.Assign)
                if position in reductions:
                    second.append(
                        statement_from_string(
                            f"{self.definitions[position].name} = "
                            f"{sources[position]}[{self.columns_tile}]"
                        )
                    )
                elif position in sweep:
                    second.append(
                        cast(
                            "ast.stmt",
                            self._untyped(
                                statement, value=self._value(statement.value)
                            ),
                        )
                    )
                elif any(store.position == position for store in sweeps):
                    target = cast("ast.Subscript", statement.targets[0])
                    second.append(
                        statement_from_string(
                            f"{cast('ast.Name', target.value).id}"
                            f"[{self.rows}, {self.columns_tile}] = {{value}}",
                            value=self._value(statement.value),
                        )
                    )
            # The first root: what its stores need, as written.
            keep: set[int] = set()
            pending = [
                use
                for store in self.stores
                if store.rows_position is None
                for use in store.uses
            ]
            pending.extend(reductions)
            while pending:
                position = pending.pop()
                if position not in keep:
                    keep.add(position)
                    pending.extend(self.definitions[position].uses)
            first: list[ast.stmt] = []
            for position, statement in enumerate(root.body):
                if position in keep or any(
                    store.position == position and store.rows_position is None
                    for store in self.stores
                ):
                    first.append(cast("ast.stmt", _clone_untyped(statement)))
                if position in scratch_stores:
                    first.append(scratch_stores[position])
            assert isinstance(root.iter, ast.Call)
            barrier = self._barrier(root.iter.func)
            sweep_target = cast("ast.Subscript", self._statement(sweeps[0]).targets[0])
            iterator = self._untyped(
                root.iter,
                args=[
                    expr_from_string(
                        f"[{cast('ast.Name', sweep_target.value).id}.size(0), {{columns}}]",
                        columns=_clone_untyped(root.iter.args[0]),
                    )
                ],
            )
            second_root = _clone_untyped(
                cast(
                    "ast.AST",
                    root.copy(
                        target=expr_from_string(f"({self.rows}, {self.columns_tile})"),
                        iter=iterator,
                        body=second,
                    ),
                )
            )
            for node in ast.walk(cast("ast.For", second_root).target):
                if isinstance(node, (ast.Name, ast.Tuple)):
                    node.ctx = ast.Store()
            first_root = _clone_untyped(cast("ast.AST", root.copy(body=first)))
        return DependentSweepFissionPlan(
            root_index=self.root_index,
            source_root_key=ast.dump(root),
            replacement_body=(
                *(
                    cast("ast.stmt", _clone_untyped(statement))
                    for statement in host.body[: self.root_index]
                ),
                *allocations,
                cast("ast.stmt", first_root),
                barrier,
                cast("ast.stmt", second_root),
                *(cast("ast.stmt", _clone_untyped(statement)) for statement in tail),
            ),
        )

    def _statement(self, store: _Store) -> ast.Assign:
        return cast("ast.Assign", self.root.body[store.position])

    def _stored_as_is(self, definition: _Definition) -> str | None:
        """The tensor whose ``[tile]`` the loop stores this definition to, in
        its own dtype: what a column loads from it is the definition's value.
        """
        for store in self.stores:
            value = self._statement(store).value
            if (
                store.rows_position is None
                and isinstance(value, ast.Name)
                and value.id == definition.name
                and store.uses == {definition.position}
                and self.tensors[store.tensor].dtype == definition.dtype
                and self.tensors[store.tensor].ndim == 1
            ):
                return store.tensor
        return None

    def _allocation(
        self, name: str, definition: _Definition, sweep: _Store
    ) -> ast.stmt:
        module = next(
            (
                alias
                for alias, value in self.globals.items()
                if value is torch and alias not in self.locals
            ),
            None,
        )
        _require(
            module is not None and definition.dtype is not None,
            "a name for torch, to allocate a reduction's vector",
        )
        dtype = str(definition.dtype).rpartition(".")[2]
        _require(getattr(torch, dtype, None) is definition.dtype, "a named dtype")
        assert isinstance(self.root.iter, ast.Call)
        return statement_from_string(
            f"{name} = {module}.empty([{{columns}}], dtype={module}.{dtype}, "
            f"device={sweep.tensor}.device)",
            columns=_clone_untyped(self.root.iter.args[0]),
        )

    def _barrier(self, tile_function: ast.expr) -> ast.stmt:
        if isinstance(tile_function, ast.Attribute):
            return statement_from_string(
                "{language}.barrier()", language=_clone_untyped(tile_function.value)
            )
        module = next(
            (
                alias
                for alias, value in self.globals.items()
                if value is hl and alias not in self.locals
            ),
            None,
        )
        _require(module is not None, "a name for helion.language")
        return statement_from_string(f"{module}.barrier()")


def _clone_untyped_field(value: object) -> object:
    if isinstance(value, ast.AST):
        return _clone_untyped(value)
    if isinstance(value, list):
        return [
            _clone_untyped(item) if isinstance(item, ast.AST) else item
            for item in value
        ]
    return value


def plan_dependent_sweep_fission(
    kernel: Kernel[Any],
    args: tuple[object, ...],
    owning_env: CompileEnvironment,
) -> DependentSweepFissionPlan | None:
    """The rewrite of ``kernel`` for ``args``, or None where it does not apply.

    Analyzed in an environment of its own, before the owning compilation
    creates any block: the proof reads the types of the kernel as written.
    """
    if (
        not owning_env.settings.cute_region_fission
        or owning_env.backend_name != "cute"
        or owning_env._is_distributed
    ):
        return None
    values = [arg.value if isinstance(arg, ConstExpr) else arg for arg in args]
    if any(
        type(value) not in (torch.Tensor, torch.nn.Parameter, int, float, bool)
        for value in values
    ):
        return None
    try:
        module = ast.parse(textwrap.dedent(inspect.getsource(kernel.fn)))
    except (OSError, SyntaxError):
        return None
    if (
        len(module.body) != 1
        or not isinstance(module.body[0], ast.FunctionDef)
        or not _candidate_source(module.body[0], kernel.fn.__globals__)
    ):
        return None
    env = create_fission_analysis_env(owning_env)
    with env:
        fake_args, constexpr_args = _fake_arguments(kernel, values, env)
        compiler = KernelCompiler(env)
        try:
            host = compiler.parse(kernel.fn, fake_args, constexpr_args)
            with host, compiler._compilation_context():
                compiler.unroll(host)
                compiler.propagate_types(host)
                plan = _Proof(host, env).plan()
        except _Decline as reason:
            log.debug("no dependent sweep fission of %s: %s", kernel.name, reason)
            return None
        except exc.Base as error:
            log.debug("no dependent sweep fission of %s: %s", kernel.name, error)
            return None
        finally:
            env.clear_container_identities()
    if not _launches_in_order(kernel, values, owning_env, plan):
        log.debug(
            "no dependent sweep fission of %s: its roots do not launch in order",
            kernel.name,
        )
        return None
    return plan


def _fake_arguments(
    kernel: Kernel[Any], values: list[object], env: CompileEnvironment
) -> tuple[list[object], dict[str, object]]:
    """The arguments of a trace of ``kernel`` in ``env``, as a bind makes them."""
    fake_args: list[object] = []
    constexpr_args: dict[str, object] = {}
    for name, value, annotation in zip(
        kernel.signature.parameters, values, kernel._annotations, strict=False
    ):
        if annotation is ConstExpr:
            fake_args.append(value)
            constexpr_args[name] = value
        else:
            fake_args.append(env.to_fake(value, ArgumentOrigin(name)))
    return fake_args, constexpr_args


def _launches_in_order(
    kernel: Kernel[Any],
    values: list[object],
    owning_env: CompileEnvironment,
    plan: DependentSweepFissionPlan,
) -> bool:
    """Whether the rewritten kernel compiles and may launch its two roots one
    after the other (``pid_type="flat"``).

    The roots are worth their own loops as launches with tiles of their own;
    in one persistent launch behind a grid barrier they share a thread block
    and lose to the loop as written.  So a kernel whose roots the backend can
    only run that way, or that does not lower as rewritten, stays as written.
    """
    env = create_fission_analysis_env(owning_env)
    with env:
        fake_args, constexpr_args = _fake_arguments(kernel, values, env)
        compiler = KernelCompiler(env)
        try:
            host = compiler.parse(kernel.fn, fake_args, constexpr_args)
            with host, compiler._compilation_context():
                compiler.unroll(host)
                apply_dependent_sweep_fission(host, plan)
                compiler.propagate_types(host)
                compiler.find_kernel_local_scratch(host)
                compiler.finalize_config()
                resolve_stable_tensor_aliases(host)
                compiler.lower(host)
                return "flat" in env.config_spec.allowed_pid_types
        except exc.Base as error:
            log.debug("the rewritten %s does not compile: %s", kernel.name, error)
            return False
        finally:
            env.clear_container_identities()


def apply_dependent_sweep_fission(
    host: HostFunction, plan: DependentSweepFissionPlan
) -> None:
    """Replace the loop of ``host`` (the raw AST) by the plan's two roots."""
    root = host.body[plan.root_index]
    assert isinstance(root, ast.For) and ast.dump(root) == plan.source_root_key
    host.body[:] = [
        cast("ast.stmt", _clone_untyped(statement))
        for statement in plan.replacement_body
    ]
