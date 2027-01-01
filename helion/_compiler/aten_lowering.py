from __future__ import annotations

import ast
from collections.abc import Callable
import dataclasses
import functools
import math
from operator import getitem
import sys
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch
from torch._inductor.codegen.simd import constant_repr
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.fx.node import Argument
from torch.fx.node import Node
from torch.fx.node import map_arg

from .. import exc
from ..language._decorators import BackendDispatchTable
from ..language._decorators import is_api_func
from ..language._tracing_ops import EXTENT_VALUE
from ..language._tracing_ops import _get_symnode
from ..language._tracing_ops import _mask_to
from ..language.creation_ops import full
from ..language.matmul_ops import MATMUL_DIM_BLOCK_IDS_META
from ..language.matmul_ops import MATMUL_FACT_ID_META
from ..language.matmul_ops import enforce_dot_requirements
from ..language.memory_ops import is_tile_index_load
from ..language.memory_ops import load
from ..language.memory_ops import store
from .ast_extension import expr_from_string
from .compile_environment import CompileEnvironment
from .compile_environment import _to_sympy
from .compile_environment import shape_env_var_hints
from .fill_value import fill_masked_value
from .fill_value import fill_value_ast
from .host_function import HostFunction
from .node_masking import apply_masking
from .node_masking import broadcasts_onto_masked_lanes
from .node_masking import cached_masked_value
from .node_masking import getitem_masked_value

if TYPE_CHECKING:
    from .helper_function import CodegenInterface


class LoweringContext:
    cg: CodegenInterface
    env: dict[Node, Argument]

    @functools.cached_property
    def where_components(self) -> dict[Node, bool]:
        return {}

    def to_ast(self, value: object) -> ast.AST:
        raise NotImplementedError


class Lowering:
    def codegen(self, ctx: LoweringContext, node: Node) -> object:
        raise NotImplementedError

    def get_masked_value(self, node: Node) -> float | bool | None:
        """Get the masked value for this node."""
        return None


MaskedValueFn = Callable[[Node], float | bool | None]


CodegenHandler = Callable[[LoweringContext, Node], object]


def _env_arg(ctx: LoweringContext, node: Node) -> Argument:
    return ctx.env[node]


@dataclasses.dataclass
class AtenLowering(Lowering):
    target: object | None = None
    masked_value_fn: MaskedValueFn | None = None
    codegen_impls: BackendDispatchTable[CodegenHandler] = dataclasses.field(
        default_factory=BackendDispatchTable
    )

    def register_codegen(
        self, backend: str
    ) -> Callable[[CodegenHandler], CodegenHandler]:
        def decorator(handler: CodegenHandler) -> CodegenHandler:
            from ..language._decorators import _register_codegen_handler

            _register_codegen_handler(self.codegen_impls, backend, handler)
            return handler

        return decorator

    def codegen(self, ctx: LoweringContext, node: Node) -> object:
        env = CompileEnvironment.current()
        handler = self.codegen_impls.lookup(
            env.codegen_name,
            backend_name=env.backend_name,
            what=f"Aten lowering codegen not registered for {self.target or 'unknown'!r}",
        )
        return handler(ctx, node)

    def get_masked_value(self, node: Node) -> float | bool | None:
        if self.masked_value_fn is not None:
            return self.masked_value_fn(node)
        return None


def passthrough_masked_value(node: Node) -> float | bool | None:
    for input_node in node.all_input_nodes:
        if isinstance(input_node.meta["val"], torch.Tensor):
            return cached_masked_value(input_node)
    return None


aten_lowering_dispatch: dict[object, Callable[[Node], Lowering]] = {}


def default_make_lowering(lowering: AtenLowering, node: Node) -> Lowering:
    return lowering


def register_lowering(
    fn: object,
    make_lowering: Callable[[AtenLowering, Node], Lowering] = default_make_lowering,
    masked_value_fn: MaskedValueFn | None = None,
) -> AtenLowering:
    assert fn not in aten_lowering_dispatch, f"Lowering for {fn} already registered"
    lowering = AtenLowering(target=fn, masked_value_fn=masked_value_fn)
    aten_lowering_dispatch[fn] = lambda node: make_lowering(lowering, node)
    return lowering


_ARANGES = (
    torch.ops.aten.arange.default,
    torch.ops.aten.arange.start,
    torch.ops.aten.arange.start_step,
)


def _shape_arguments(user: Node) -> list[tuple[int | str, Argument]]:
    """``user``'s arguments that give a tensor's shape (a size, shape, length
    or output size, or an arange's end), each with its position in
    ``user.args`` or its name in ``user.kwargs``."""
    if isinstance(user.target, torch._ops.OpOverload):
        parameters = [argument.name for argument in user.target._schema.arguments]
    elif is_api_func(user.target):
        parameters = list(user.target._signature.parameters)
    else:
        return []
    found: list[tuple[int | str, Argument]] = []
    for position, name in enumerate(parameters):
        if name not in {"size", "shape", "length", "output_size"} and not (
            user.target in _ARANGES and name == "end"
        ):
            continue
        if position < len(user.args):
            found.append((position, user.args[position]))
        elif name in user.kwargs:
            found.append((name, user.kwargs[name]))
    return found


def _keep_shape_size_reads(node: Node) -> None:
    """Keep physical tile extents in shape parameters."""
    physical: Node | None = None

    def physical_size(arg: Node) -> Node:
        nonlocal physical
        if arg is not node:
            return arg
        if physical is None:
            with node.graph.inserting_before(node):
                physical = node.graph.call_function(
                    _get_symnode,
                    (
                        CompileEnvironment.current().sympy_debug(
                            _to_sympy(node.meta["val"])
                        ),
                    ),
                )
            physical.meta.update(node.meta)
            physical.meta["helion_host_scalar"] = False
        return physical

    for user in list(node.users):
        args, kwargs = list(user.args), dict(user.kwargs)
        for key, argument in _shape_arguments(user):
            if isinstance(key, int):
                args[key] = map_arg(argument, physical_size)
            else:
                kwargs[key] = map_arg(argument, physical_size)
        if tuple(args) != user.args or kwargs != user.kwargs:
            user.args, user.kwargs = tuple(args), kwargs


def _restated(
    value: torch.SymInt | torch.SymFloat | torch.SymBool, expr: sympy.Basic
) -> int | float | bool | torch.SymInt | torch.SymFloat | torch.SymBool:
    """``value`` with the expression ``expr``: a constant once ``expr`` is one."""
    shape_env = CompileEnvironment.current().shape_env
    if isinstance(value, torch.SymBool):
        if expr in (sympy.true, sympy.false):
            return bool(expr)
        # A SymBool's expression is a sympy boolean rather than an Expr.
        # pyrefly: ignore [bad-argument-type]
        return shape_env.create_symboolnode(expr)
    assert isinstance(expr, sympy.Expr)
    # An int kernel argument is an unbacked symbol, which Helion still gives
    # a hint (``var_to_val``); a value over one must not take a hint.
    hint = (
        None
        if free_unbacked_symbols(expr)
        else expr.xreplace(shape_env_var_hints(shape_env))
    )
    if hint is not None and not hint.is_number:
        hint = None
    if isinstance(value, torch.SymInt):
        if isinstance(expr, sympy.Integer):
            return int(expr)
        return shape_env.create_symintnode(
            expr, hint=None if hint is None else int(hint)
        )
    if isinstance(expr, sympy.Number):
        return float(expr)
    return shape_env.create_symfloatnode(
        expr, hint=None if hint is None else float(hint)
    )


def restate_reduction_extents() -> dict[sympy.Symbol, sympy.Expr]:
    """Each reduction dim's block size symbol -> the dim's extent, once the
    sizes of the dims computed from another dim's size read that dim's
    extent.

    A read of a reduction dim's size (``row.size(1)`` for ``row =
    x[tile, :]``) traces as the dim's block size symbol, which
    ``resolve_reduction_sizes`` then reads as the extent.  A dim sized from
    such a read (``x[tile, n:]`` for ``n = row.size(1) // 2``) was registered
    over the symbol, so its mask and its block size read the block size where
    the extent was meant.  A dim whose size is a block's own symbol (sized by
    a shape read, ``_keep_shape_size_reads``) keeps it."""
    env = CompileEnvironment.current()
    extents: dict[sympy.Symbol, sympy.Expr] = {}
    for info in env.block_sizes:
        if not info.reduction or not isinstance(info.size, (int, torch.SymInt)):
            continue
        size = _to_sympy(info.size)
        if env.get_block_id(size) is not None:
            continue
        # A dim's size reads only the dims registered before it.
        extent = size.xreplace(extents)
        if isinstance(info.size, torch.SymInt) and extent != size:
            restated = _restated(info.size, extent)
            assert isinstance(restated, (int, torch.SymInt))
            info.size = restated
        extents[info.symbol()] = extent
    return extents


def _shape_scalars(graph: torch.fx.Graph) -> set[Node]:
    """The scalars a shape parameter of ``graph`` reads (``_shape_arguments``),
    directly or through other scalars."""
    pending: list[Node] = []
    for user in graph.nodes:
        for _key, argument in _shape_arguments(user):
            map_arg(argument, pending.append)
    scalars: set[Node] = set()
    while pending:
        node = pending.pop()
        if node in scalars or not isinstance(
            node.meta.get("val"), (torch.SymInt, torch.SymFloat, torch.SymBool)
        ):
            continue
        scalars.add(node)
        pending.extend(node.all_input_nodes)
    return scalars


def resolve_reduction_sizes(
    graph: torch.fx.Graph, extents: dict[sympy.Symbol, sympy.Expr]
) -> None:
    """Read a full slice's logical extent, independent of padding or chunk
    size, and so do the scalars computed from it (``extents``, from
    ``restate_reduction_extents``), but for those a shape reads."""
    env = CompileEnvironment.current()
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target not in (
            torch.ops.aten.sym_size.int,
            _get_symnode,
        ):
            continue
        block_id = env.get_block_id(node.meta["val"])
        if block_id is None or not env.block_sizes[block_id].reduction:
            continue
        _keep_shape_size_reads(node)
        size = env.block_sizes[block_id].size
        assert isinstance(size, (int, torch.SymInt))
        # Keep the scalar node's identity: nested graph captures can refer to
        # it outside FX's users map. Inline literal values on ordinary FX edges
        # as before, while keeping their source addressable for those captures.
        node.target = _get_symnode
        size_expr = _to_sympy(size)
        node.args = (
            str(size) if isinstance(size, int) else env.sympy_debug(size_expr),
        )
        node.kwargs = {}
        node.meta["val"] = size
        node.meta["helion_host_scalar"] = isinstance(size, int) or (
            HostFunction.current().is_host_scalar_expr(size_expr)
        )
        if isinstance(size, int):
            for user in list(node.users):
                user.args, user.kwargs = map_arg(
                    (user.args, user.kwargs),
                    lambda arg, extent=size, source=node: (
                        extent if arg is source else arg
                    ),
                )
    # The scalars computed from a size read, here or in an enclosing graph
    # (a nested graph reads those through ``_get_symnode``), traced over the
    # dim's block size symbol too.  Those a shape reads keep it, as does a
    # value that is exactly a block's symbol: the shapes traced over the
    # symbol (an ``hl.arange`` of such a value, and the dims later lowering
    # registers for them) read it as the block size.  A capture a shape reads
    # still prints the extent's value for its uses, as a root graph's own
    # lowering of such a value does (``user_sympy_expr``).
    shape_scalars = _shape_scalars(graph)
    for node in graph.nodes:
        value = node.meta.get("val")
        if not isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            continue
        expr = value.node.expr
        if env.get_block_id(expr) is not None or not (
            expr.free_symbols & extents.keys()
        ):
            continue
        extent = expr.xreplace(extents)
        if node in shape_scalars:
            if node.target is _get_symnode:
                node.meta[EXTENT_VALUE] = _restated(value, extent)
            continue
        node.meta["val"] = _restated(value, extent)
        if node.target is _get_symnode:
            node.args = (env.sympy_debug(extent),)
            node.meta["helion_host_scalar"] = (
                HostFunction.current().is_host_scalar_expr(extent)
            )


sym_size_lowering = register_lowering(torch.ops.aten.sym_size.int)


@sym_size_lowering.register_codegen("common")
def codegen_sym_size(ctx: LoweringContext, node: Node) -> object:
    val = node.meta["val"]
    assert isinstance(
        val, (int, float, bool, torch.SymInt, torch.SymBool, torch.SymFloat)
    )
    return val


getitem_lowering = register_lowering(getitem, masked_value_fn=getitem_masked_value)


@getitem_lowering.register_codegen("common")
def codegen_getitem(ctx: LoweringContext, node: Node) -> object:
    assert not node.kwargs, "getitem kwargs not supported"
    lhs, rhs = map_arg(node.args, lambda arg: _env_arg(ctx, arg))
    assert isinstance(lhs, (list, tuple))
    assert isinstance(rhs, int)
    return lhs[rhs]


full_lowering = register_lowering(
    torch.ops.aten.full.default,
    masked_value_fn=lambda n: fill_masked_value(n.args[1], n.meta["val"].dtype),
)


scalar_tensor_lowering = register_lowering(
    torch.ops.aten.scalar_tensor.default,
)


where_lowering = register_lowering(torch.ops.aten.where.self)


# A tile index may be held wider than its FX dtype, as may arithmetic on
# symbolic integers. Only select in the traced dtype for values whose
# representation is known, and change a chain of selections together.
_WHERE_INTS = frozenset(
    {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
)
_WHERE_FLOATS = frozenset({torch.float16, torch.bfloat16, torch.float32, torch.float64})


def _integer_load_arithmetic(node: Node) -> bool:
    # The low bits of a sum, difference or product with a literal are
    # independent of the device's choice of intermediate width. Recover
    # those bits in the input's dtype before widening to the where's.
    if (
        node.target
        not in (
            torch.ops.aten.add.Tensor,
            torch.ops.aten.sub.Tensor,
            torch.ops.aten.mul.Tensor,
        )
        or node.kwargs
    ):
        return False
    left, right = node.args
    return (
        isinstance(left, Node)
        and left.target is load
        and not is_tile_index_load(left)
        and type(right) is int
        and left.meta["val"].dtype in _WHERE_INTS
        and left.meta["val"].dtype == node.meta["val"].dtype
    )


def _where_loads_and_readers(
    node: Node, seen: set[Node], cache: dict[Node, bool]
) -> bool:
    """Can the whole connected set of selections use PyTorch's dtypes?

    Narrowing just an inner where from Int64 to Int8 can turn a surrounding
    where with a UInt8 operand into a UInt8 selection, losing negative
    values. Walk both ways, stopping at a typed read, never at a coordinate
    or an operation whose device promotion we do not know.
    """
    pending = [node]
    while pending:
        current = pending.pop()
        if current in cache:
            return cache[current]
        if current in seen:
            continue
        seen.add(current)
        if current.target is torch.ops.aten.where.self:
            category = (
                _WHERE_FLOATS
                if current.meta["val"].dtype.is_floating_point
                else _WHERE_INTS
            )
            for arm in current.args[1:]:
                if not isinstance(arm, Node):
                    return False
                value = arm.meta.get("val")
                if not isinstance(value, torch.Tensor) or value.dtype not in category:
                    return False
                if arm.target is torch.ops.aten.where.self:
                    pending.append(arm)
                elif arm.target is load:
                    if is_tile_index_load(arm):
                        return False
                elif not _integer_load_arithmetic(arm):
                    return False
        for user in current.users:
            if (
                user.target is torch.ops.aten.where.self
                and current.target is not _mask_to
                or user.target is _mask_to
                and user.args[0] is current
            ):
                pending.append(user)
            elif user.target is store and user.args[2] is current:
                continue
            elif user.target not in (
                torch.ops.prims.convert_element_type.default,
                torch.ops.aten.sum.default,
                torch.ops.aten.sum.dim_IntList,
            ):
                return False
    return True


def _where_promotion(ctx: LoweringContext, node: Node) -> torch.dtype | None:
    left, right = node.args[1:]
    if not isinstance(left, Node) or not isinstance(right, Node):
        return None
    a, b = left.meta.get("val"), right.meta.get("val")
    if (
        not isinstance(a, torch.Tensor)
        or not isinstance(b, torch.Tensor)
        or a.dtype == b.dtype
    ):
        return None
    # PyTorch selects the byte pair in Int16 and the two half formats
    # in Float32. A scalar beside a tile may narrow to the tile's dtype.
    if (
        (a.ndim == 0) == (b.ndim == 0)
        and {a.dtype, b.dtype} != {torch.int8, torch.uint8}
        # Even when device promotion agrees, a bf16 operand requires
        # exact widening if this selection is a reader of another one.
        and torch.bfloat16 not in (a.dtype, b.dtype)
    ):
        return None
    cache = ctx.where_components
    if node not in cache:
        seen: set[Node] = set()
        eligible = _where_loads_and_readers(node, seen, cache)
        cache.update(dict.fromkeys(seen, eligible))
    # Triton selects between two tiles of the two halves in fp16, which holds no 1e30 of a bf16
    # one.  It converts a 0-d arm of one half to the other in one step, which ptxas can merge
    # with an integer cast of the selection (``TritonHandlerOpOverrides.to_dtype``).
    halves = {a.dtype, b.dtype} == {torch.float16, torch.bfloat16}
    return node.meta["val"].dtype if halves or cache[node] else None


@where_lowering.register_codegen("common")
def codegen_where(ctx: LoweringContext, node: Node) -> object:
    env = CompileEnvironment.current()
    cond, x, y = map_arg(node.args, lambda arg: _env_arg(ctx, arg))

    def ensure_ast(value: object) -> ast.AST:
        if isinstance(value, ast.AST):
            return value
        if isinstance(value, (int, float, bool)):
            return expr_from_string(constant_repr(value))
        raise AssertionError(f"unsupported where operand: {type(value)!r}")

    x_ast, y_ast = ensure_ast(x), ensure_ast(y)
    if (
        env.codegen_name in ("triton", "pallas")
        and (dtype := _where_promotion(ctx, node)) is not None
    ):
        left, right = node.args[1:]
        assert isinstance(left, Node) and isinstance(right, Node)

        def promote(source: Node, expr: ast.AST) -> ast.AST:
            original = source.meta["val"].dtype
            if _integer_load_arithmetic(source):
                expr = env.backend.cast_ast(expr, original)
            return env.backend.cast_where_arm(expr, original, dtype)

        x_ast, y_ast = promote(left, x_ast), promote(right, y_ast)
    elif env.backend.uses_triton_compiler and (
        isinstance(output := node.meta.get("val"), torch.Tensor)
        and output.dtype in (torch.float32, torch.float64, torch.bfloat16)
    ):
        # tl.where promotes a wide integer beside bf16 to fp32. A folded
        # predicate can erase the selection and fuse that conversion with
        # a subsequent cast or store. Keep the same selection precision.
        from .triton.backend import integer_float_operand

        left, right = node.args[1:]
        if isinstance(left, Node):
            x_ast = integer_float_operand(
                x_ast, left.meta.get("val"), output.dtype, node
            )
        if isinstance(right, Node):
            y_ast = integer_float_operand(
                y_ast, right.meta.get("val"), output.dtype, node
            )
    return expr_from_string(
        env.backend.where_expr("{cond}", "{x}", "{y}"),
        cond=ensure_ast(cond),
        x=x_ast,
        y=y_ast,
    )


def _number_ast(ctx: LoweringContext, arg: object, dtype: torch.dtype) -> ast.AST:
    """The value ``arg`` that fills a tensor of ``dtype``: a number written
    in the kernel, or the node of a scalar or of a 0-d tensor
    (``fill_value.fill_value_ast``)."""
    if not isinstance(arg, Node):
        return fill_value_ast(ctx.cg, arg, arg, dtype, constant_repr)
    return fill_value_ast(
        ctx.cg, arg.meta["val"], _env_arg(ctx, arg), dtype, constant_repr
    )


@full_lowering.register_codegen("common")
def codegen_full(ctx: LoweringContext, node: Node) -> object:
    env = CompileEnvironment.current()
    size = map_arg(node.args[0], lambda n: n.meta["val"])
    dtype = node.kwargs.get("dtype", torch.get_default_dtype())
    assert isinstance(dtype, torch.dtype)
    device = node.kwargs.get("device", env.device)
    assert device == env.device, f"expected {env.device}, got {device}"
    assert not node.kwargs.get("pin_memory"), "pin_memory not supported"
    value_ast = _number_ast(ctx, node.args[1], dtype)
    # pyrefly: ignore [not-iterable]
    shape_dims = ctx.cg.device_function.tile_strategy.shape_dims([*size])
    return expr_from_string(
        env.backend.full_expr(shape_dims, "{value}", dtype),
        value=value_ast,
    )


@scalar_tensor_lowering.register_codegen("common")
def codegen_scalar_tensor(ctx: LoweringContext, node: Node) -> object:
    env = CompileEnvironment.current()
    dtype = node.kwargs.get("dtype", torch.get_default_dtype())
    assert isinstance(dtype, torch.dtype)
    device = node.kwargs.get("device", env.device)
    assert device == env.device, f"expected {env.device}, got {device}"
    layout = node.kwargs.get("layout", torch.strided)
    assert layout in (None, torch.strided), f"layout={layout}"
    assert not node.kwargs.get("pin_memory"), "pin_memory not supported"
    value_ast = _number_ast(ctx, node.args[0], dtype)
    return expr_from_string(
        env.backend.full_expr([], "{value}", dtype),
        value=value_ast,
    )


unsqueeze_lowering = register_lowering(
    torch.ops.aten.unsqueeze.default,
    masked_value_fn=passthrough_masked_value,
)


@unsqueeze_lowering.register_codegen("common")
def codegen_unsqueeze(ctx: LoweringContext, node: Node) -> object:
    assert not node.kwargs, "getitem kwargs not supported"
    tensor, dim = map_arg(node.args, lambda arg: _env_arg(ctx, arg))
    assert isinstance(tensor, ast.AST)
    assert isinstance(dim, int)
    source = node.args[0]
    assert isinstance(source, Node)
    ndim = source.meta["val"].ndim
    if dim < 0:
        dim += ndim + 1
    assert 0 <= dim <= ndim, f"Invalid dim {dim} for tensor with {ndim} dims"
    tile_strategy = ctx.cg.device_function.tile_strategy
    # A value of one element may be a scalar in the code, which takes no
    # subscript by its typed dims
    block = tile_strategy.one_element_block(
        tensor, source.meta["val"].shape, node.meta["val"].size()
    )
    if block is not None:
        return block
    args = [":"] * ndim
    args.insert(dim, "None")
    args = tile_strategy.physical_keys(node.meta["val"].size(), args)
    return expr_from_string(
        f"{{tensor}}[{', '.join(args)}]",
        tensor=tensor,
    )


squeeze_lowering = register_lowering(
    torch.ops.aten.squeeze.dim,
    masked_value_fn=passthrough_masked_value,
)


view_lowering = register_lowering(
    torch.ops.aten.view.default,
    masked_value_fn=passthrough_masked_value,
)


reshape_lowering = register_lowering(
    torch.ops.aten.reshape.default,
    masked_value_fn=passthrough_masked_value,
)


argmax_lowering = register_lowering(torch.ops.aten.argmax.default)


argmin_lowering = register_lowering(torch.ops.aten.argmin.default)


constant_pad_nd_lowering = register_lowering(torch.ops.aten.constant_pad_nd.default)


def _argreduce_schema(node: Node) -> tuple[torch.Tensor, int | None, bool]:
    input_node = cast("Node", node.args[0])
    input_val = input_node.meta["val"]
    assert isinstance(input_val, torch.Tensor)
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    if dim is None:
        keepdim = (
            bool(node.args[2])
            if len(node.args) > 2
            else bool(node.kwargs.get("keepdim", False))
        )
        return input_val, None, keepdim
    if not isinstance(dim, int):
        raise exc.BackendUnsupported(
            CompileEnvironment.current().backend_name,
            f"{node.target} with a non-integer dim",
        )
    if dim < 0:
        dim += input_val.ndim
    if not (0 <= dim < input_val.ndim):
        raise exc.ReductionDimInvalidForShape(dim, input_val.shape)
    keepdim = (
        bool(node.args[2])
        if len(node.args) > 2
        else bool(node.kwargs.get("keepdim", False))
    )
    return input_val, dim, keepdim


def _normalize_argreduce_dim(node: Node) -> tuple[torch.Tensor, int]:
    input_val, dim, _ = _argreduce_schema(node)
    if dim is None:
        raise exc.BackendUnsupported(
            CompileEnvironment.current().backend_name,
            f"{node.target} without an explicit integer dim",
        )
    return input_val, dim


def _triton_argreduce(ctx: LoweringContext, node: Node, reduction_type: str) -> ast.AST:
    tensor = map_arg(node.args[0], lambda arg: _env_arg(ctx, arg))
    assert isinstance(tensor, ast.AST)
    input_val, dim, keepdim = _argreduce_schema(node)
    assert isinstance(input_val, torch.Tensor)
    fn = "argmax" if reduction_type == "argmax" else "argmin"
    backend = CompileEnvironment.current().backend
    dtype_str = backend.dtype_str(node.meta["val"].dtype)
    if dim is None:
        flat_shape = ctx.cg.device_function.tile_strategy.shape_str([input_val.numel()])
        tensor = expr_from_string(
            backend.reshape_expr("{tensor}", flat_shape), tensor=tensor
        )
        reduced = f"tl.{fn}({{tensor}}, axis=0).to({dtype_str})"
    else:
        reduced = f"tl.{fn}({{tensor}}, axis={dim}).to({dtype_str})"
    if keepdim:
        output_val = node.meta["val"]
        assert isinstance(output_val, torch.Tensor)
        shape_dims = ctx.cg.device_function.tile_strategy.shape_dims(
            [*output_val.size()]
        )
        output_shape = ctx.cg.device_function.tile_strategy.shape_str(
            [*output_val.size()]
        )
        if output_val.numel() == 1:
            reduced = backend.full_expr(shape_dims, reduced, output_val.dtype)
        else:
            reduced = backend.reshape_expr(reduced, output_shape)
    return expr_from_string(reduced, tensor=tensor)


def _pallas_argreduce(ctx: LoweringContext, node: Node, reduction_type: str) -> ast.AST:
    tensor = map_arg(node.args[0], lambda arg: _env_arg(ctx, arg))
    assert isinstance(tensor, ast.AST)
    input_val, dim, keepdim = _argreduce_schema(node)
    assert isinstance(input_val, torch.Tensor)
    backend = CompileEnvironment.current().backend
    if dim is None:
        flat_shape = ctx.cg.device_function.tile_strategy.shape_str([input_val.numel()])
        tensor = ctx.cg.lift(
            expr_from_string(
                backend.reshape_expr("{tensor}", flat_shape), tensor=tensor
            ),
            dce=True,
            prefix="flat",
        )
        dim = 0
    reduced = backend.argreduce_result_expr(
        "{tensor}",
        f"lax.broadcasted_iota(jnp.int32, {{tensor}}.shape, {dim})",
        reduction_type,
        dim,
        node.meta["val"].dtype,
        dtype=input_val.dtype,
    )
    if keepdim:
        output_val = node.meta["val"]
        assert isinstance(output_val, torch.Tensor)
        shape_dims = ctx.cg.device_function.tile_strategy.shape_dims(
            [*output_val.size()]
        )
        output_shape = ctx.cg.device_function.tile_strategy.shape_str(
            [*output_val.size()]
        )
        if output_val.numel() == 1:
            reduced = backend.full_expr(shape_dims, reduced, output_val.dtype)
        else:
            reduced = backend.reshape_expr(reduced, output_shape)
    return expr_from_string(reduced, tensor=tensor)


# The dtypes that read all-clear bits as zero (not float8_e8m0fnu, which reads
# them as 2^-127, nor the packed sub-byte dtypes).
_ZERO_BITS_READ_AS_ZERO = frozenset(
    {
        torch.bool,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
        torch.uint16,
        torch.uint32,
        torch.uint64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
    }
)


def view_dtype_masked_value(node: Node) -> float | bool | None:
    """A view reinterprets bits, so its masked lanes keep a known value only
    where the source's is a known bit pattern: an integer or bool zero, all
    bits clear.  A floating masked value of zero may be -0.0, since masked
    values don't track the sign of zero (``-x`` of a masked 0 is tracked as
    0).  All-clear bits read as zero in the target dtype if it is one of
    ``_ZERO_BITS_READ_AS_ZERO``."""
    source, dtype = node.args[:2]
    assert isinstance(source, Node) and isinstance(dtype, torch.dtype)
    source_dtype = source.meta["val"].dtype
    if (
        source_dtype.is_floating_point
        or source_dtype.is_complex
        or dtype not in _ZERO_BITS_READ_AS_ZERO
        or cached_masked_value(source) != 0
    ):
        return None
    if dtype == torch.bool:
        return False
    return 0.0 if dtype.is_floating_point else 0


view_dtype_lowering = register_lowering(
    torch.ops.aten.view.dtype,
    masked_value_fn=view_dtype_masked_value,
)


alias_lowering = register_lowering(
    torch.ops.aten.alias.default,
    masked_value_fn=passthrough_masked_value,
)


@alias_lowering.register_codegen("common")
def codegen_alias(ctx: LoweringContext, node: Node) -> object:
    """Alias is a no-op view, just pass through the input tensor."""
    tensor = map_arg(node.args[0], lambda arg: _env_arg(ctx, arg))
    assert isinstance(tensor, ast.AST)
    return tensor


def is_full_slice(node: Node) -> bool:
    """``node`` is an ``aten.slice.Tensor`` that keeps its whole dimension (start 0, an end at or past the size,
    step 1): a no-op view, which ``codegen_alias`` lowers.  A subscript such as ``tile.index[:, None]`` written in a
    helper function traces as one (and an ``unsqueeze``); Inductor's slice lowering returns a view of it that the
    device code cannot hold."""
    if node.target is not torch.ops.aten.slice.Tensor:
        return False
    names = ("self", "dim", "start", "end", "step")
    values = dict(zip(names, (*node.args,), strict=False))
    values.update(node.kwargs)
    source, dim = values.get("self"), values.get("dim", 0)
    start, end, step = values.get("start"), values.get("end"), values.get("step", 1)
    if not (
        isinstance(source, Node)
        and isinstance(dim, int)
        and start in (None, 0)
        and step == 1
    ):
        return False
    if end is None or (isinstance(end, int) and end >= sys.maxsize):
        return True
    size = (
        source.meta["val"].shape[dim]
        if isinstance(source.meta.get("val"), torch.Tensor)
        else None
    )
    return isinstance(size, int) and isinstance(end, int) and end >= size


permute_lowering = register_lowering(
    torch.ops.aten.permute.default,
    masked_value_fn=passthrough_masked_value,
)


def _stack_fill_fits_dtype(value: float | bool, dtype: torch.dtype) -> bool:
    """Whether a nonzero masked value survives a stack operand cast."""
    if dtype.is_floating_point:
        if abs(value) == math.inf:
            return dtype in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.float64,
            )
        info = torch.finfo(dtype)
        if not info.tiny <= abs(value) <= info.max:
            # A target may flush subnormal values.
            return False
        number = float(value)
        mantissa, _ = math.frexp(number)
        return number == value and (mantissa * (2 / info.eps)).is_integer()
    if dtype.is_complex:
        return False
    if dtype == torch.bool:
        return value == 1
    info = torch.iinfo(dtype)
    return info.min <= value <= info.max and int(value) == value


def stack_masked_value(node: Node) -> float | bool | None:
    tensors = node.args[0]
    assert isinstance(tensors, (tuple, list))
    inputs = [
        source
        for source in node.all_input_nodes
        if isinstance(source.meta["val"], torch.Tensor)
    ]
    values = {cached_masked_value(source) for source in inputs}
    if len(values) != 1:
        return None
    value = values.pop()
    # This selector and its operand casts belong to Triton's stack lowering.
    # Other backends can consume the original stack as a virtual operand.
    if value is None or CompileEnvironment.current().codegen_name != "triton":
        return value
    # A non-power-of-two selector also has zero-filled physical lanes.
    if value != 0 and len(tensors).bit_count() != 1:
        return None
    dtypes = {source.meta["val"].dtype for source in inputs}
    dtypes.add(node.meta["val"].dtype)
    casts_operands = len(dtypes) > 1 or bool(dtypes & {torch.float16, torch.bfloat16})
    if casts_operands and any(
        source.target not in (load, full, _mask_to) for source in inputs
    ):
        # A logical fill can look exactly representable after intermediate
        # arithmetic already lost precision. Only a load or an explicit fill
        # establishes the lane value directly before materialization or promotion.
        return None
    if value == 0:
        return value
    return (
        value if all(_stack_fill_fits_dtype(value, dtype) for dtype in dtypes) else None
    )


stack_lowering = register_lowering(
    torch.ops.aten.stack.default,
    masked_value_fn=stack_masked_value,
)


def expand_masked_value(node: Node) -> float | bool | None:
    (input_node, *_) = node.all_input_nodes
    if broadcasts_onto_masked_lanes(input_node, node):
        return None
    return cached_masked_value(input_node)


expand_lowering = register_lowering(
    torch.ops.aten.expand.default,
    masked_value_fn=expand_masked_value,
)


def apply_dot_requirements(lowering: AtenLowering, node: Node) -> Lowering:
    """Apply min_dot_size requirements to the config_spec"""
    assert not node.kwargs, "dot kwargs not supported"
    assert len(node.args) in (2, 3)
    lproxy, rproxy = map_arg(node.args[-2:], lambda arg: arg.meta["val"])
    assert isinstance(lproxy, torch.Tensor)
    assert isinstance(rproxy, torch.Tensor)
    # Update config spec min sizes for M, N, K
    fact_id = enforce_dot_requirements(lproxy, rproxy)
    node.meta[MATMUL_FACT_ID_META] = fact_id
    fact = CompileEnvironment.current().config_spec.matmul_facts[fact_id]
    output_ndim = max(fact.lhs_ndim, fact.rhs_ndim)
    node.meta[MATMUL_DIM_BLOCK_IDS_META] = (
        *(None for _ in range(output_ndim - 2)),
        fact.m_block_id,
        fact.n_block_id,
    )
    # inputs to the dot operation must be zero-masked
    *maybe_acc, lnode, rnode = node.args
    assert isinstance(lnode, Node)
    assert isinstance(rnode, Node)
    lnode = apply_masking(lnode, base_node=node, other=0)
    rnode = apply_masking(rnode, base_node=node, other=0)
    node.args = (*maybe_acc, lnode, rnode)
    return lowering


def matmul_masked_value(node: Node) -> float | bool | None:
    """Propagate zero padding through a matmul under fast-math semantics."""
    if not CompileEnvironment.current().settings.fast_math:
        # In strict mode, zero multiplied by NaN or infinity is not zero.
        return None
    lhs, rhs = cast("tuple[Node, Node]", node.args[:2])
    return (
        0 if cached_masked_value(lhs) == 0 and cached_masked_value(rhs) == 0 else None
    )


bmm_lowering = register_lowering(
    torch.ops.aten.bmm.default,
    apply_dot_requirements,
    masked_value_fn=matmul_masked_value,
)


mm_lowering = register_lowering(
    torch.ops.aten.mm.default,
    apply_dot_requirements,
    masked_value_fn=matmul_masked_value,
)


def _apply_bmm_dot_dtype_requirements(_lowering: AtenLowering, node: Node) -> Lowering:
    """Strip bmm.dtype's ScalarType arg and reuse the ordinary bmm lowering."""
    node.args = tuple(a for a in node.args if isinstance(a, Node))
    return apply_dot_requirements(bmm_lowering, node)


register_lowering(
    torch.ops.aten.bmm.dtype,
    _apply_bmm_dot_dtype_requirements,
)


addmm_lowering = register_lowering(
    torch.ops.aten.addmm.default,
    apply_dot_requirements,
)


baddbmm_lowering = register_lowering(
    torch.ops.aten.baddbmm.default,
    apply_dot_requirements,
)


iota_lowering = register_lowering(torch.ops.prims.iota.default)


arange_default_lowering = register_lowering(torch.ops.aten.arange.default)


def rolled_reduction_iota_index(ctx: LoweringContext, node: Node) -> str | None:
    """The rolled reduction loop's index, for an iota over its reduction dim.

    ``torch.tril``'s column iota of an ``x[tile, :]`` row, or
    ``hl.arange(row.size(1))``, spans the row's reduction dim, so inside the
    rolled reduction loop it holds the positions of the current chunk.
    """
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor) or val.ndim != 1:
        return None
    return ctx.cg.rolled_reduction_index_var(val.shape[0])


def _node_dtype_kwarg(node: Node) -> torch.dtype | None:
    dtype = node.kwargs.get("dtype")
    return dtype if isinstance(dtype, torch.dtype) else None


sort_lowering = register_lowering(torch.ops.aten.sort.default)


def _make_gather_lowering(lowering: AtenLowering, node: Node) -> Lowering:
    source = cast("Node", node.args[0]).meta["val"]
    if source.ndim == 0:
        raise exc.BackendUnsupported(
            CompileEnvironment.current().backend_name,
            "torch.gather with a scalar source",
        )
    return lowering


# A gather's masked-off lanes read the source at (masked) index 0, which is
# real data, so its masked value is unknown.
gather_lowering = register_lowering(
    torch.ops.aten.gather.default, _make_gather_lowering
)


topk_lowering = register_lowering(torch.ops.aten.topk.default)


def topk_args(node: torch.fx.Node) -> tuple[torch.fx.Node, int, int, bool]:
    """``(source, k, dim, largest)`` of a ``torch.topk`` node, ``dim`` made
    non-negative."""
    source, k = node.args[:2]
    dim = node.args[2] if len(node.args) > 2 else node.kwargs.get("dim", -1)
    largest = node.args[3] if len(node.args) > 3 else node.kwargs.get("largest", True)
    assert isinstance(source, torch.fx.Node)
    assert isinstance(k, int), f"topk k must be int, got {type(k)}"
    assert isinstance(dim, int), f"topk dim must be int, got {type(dim)}"
    assert isinstance(largest, bool), f"topk largest must be bool, got {type(largest)}"
    ndim = source.meta["val"].ndim
    return source, k, dim % ndim if ndim else 0, largest
