"""Triton-backend ``register_codegen`` handlers for the aten lowerings whose
lowering objects live in ``helion/_compiler/aten_lowering.py``.

Backend-specific codegen bodies live here (not in the backend-neutral
``aten_lowering`` module).  Importing this module runs the
``@<op>_lowering.register_codegen("triton")`` registrations; ``aten_lowering``
imports it at the bottom so registration keeps the same eager timing as before.
"""

from __future__ import annotations

import ast
import hashlib
from itertools import starmap
from operator import getitem
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch
from torch._inductor.utils import triton_type
from torch.fx.node import Node
from torch.fx.node import map_arg

from ... import exc
from ..._compat import is_hip
from ..._utils import next_power_of_2
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..aten_lowering import AtenLowering
from ..aten_lowering import Lowering
from ..aten_lowering import _env_arg
from ..aten_lowering import _node_dtype_kwarg
from ..aten_lowering import _triton_argreduce
from ..aten_lowering import addmm_lowering
from ..aten_lowering import arange_default_lowering
from ..aten_lowering import argmax_lowering
from ..aten_lowering import argmin_lowering
from ..aten_lowering import baddbmm_lowering
from ..aten_lowering import bmm_lowering
from ..aten_lowering import expand_lowering
from ..aten_lowering import gather_lowering
from ..aten_lowering import iota_lowering
from ..aten_lowering import mm_lowering
from ..aten_lowering import permute_lowering
from ..aten_lowering import reshape_lowering
from ..aten_lowering import sort_lowering
from ..aten_lowering import squeeze_lowering
from ..aten_lowering import stack_lowering
from ..aten_lowering import topk_lowering
from ..aten_lowering import view_dtype_lowering
from ..aten_lowering import view_lowering
from ..compile_environment import CompileEnvironment
from ..compile_environment import _symint_sympy_expr
from ..device_function import DeviceFunction
from ..device_function import find_block_size_symbols
from ..dtype_utils import WIDE_INTEGERS
from ..indexing_strategy import broadcast_width
from ..inductor_lowering import to_symint
from ..matmul_utils import emit_tl_dot_with_padding
from ..node_masking import cached_masked_value
from ..view_order import regrouped_literals
from ..view_order import viewed_shape
from .backend import integer_float_operand
from .tracing_ops import _tile_mask_expr
from .tracing_ops import broadcast_selected_singletons

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..aten_lowering import LoweringContext
    from ..view_order import Regrouped


class DeviceAssertionLowering(Lowering):
    """``torch._assert_async(predicate, message)``: the kernel stops where the predicate
    is false.  Triton's ``tl.device_assert`` does so in debug mode only."""

    def __init__(self, node: Node) -> None:
        super().__init__()
        predicate, _ = node.args
        assert isinstance(predicate, Node)
        env = CompileEnvironment.current()
        if not all(env.known_equal(size, 1) for size in predicate.meta["val"].shape):
            # A tile has lanes behind the end of its tensor.
            raise exc.BackendUnsupported(
                "triton",
                "torch._assert_async of a tensor that is not known to have one "
                "element; check torch.all(...) of it",
            )

    def codegen(self, ctx: LoweringContext, node: Node) -> None:
        predicate, message = node.args
        assert isinstance(predicate, Node)
        assert isinstance(message, str)
        value = predicate.meta["val"]
        env = CompileEnvironment.current()
        value_ast = _env_arg(ctx, predicate)
        assert isinstance(value_ast, ast.AST)
        if value.dtype != torch.bool:
            # A 16-bit quotient may be held in fp32, where it is not zero yet.
            value_ast = env.backend.cast_ast(value_ast, value.dtype)
            value_ast = expr_from_string("{value} != 0", value=value_ast)
        function = _device_check_function(message)
        statement = statement_from_string(f"{function}({{value}})", value=value_ast)
        ctx.cg.device_function.mark_generated_module_statement(statement)
        ctx.cg.add_statement(statement)


def _device_check_function(message: str) -> str:
    """The function of the kernel's module that a check with ``message`` calls:

        @triton.jit
        def _helion_device_check_<digest>(condition):
            if tl.constexpr(hasattr(condition, 'handle') and ...):
                assert condition, 'negative'        # in Triton's interpreter
            else:
                _helion_stop_unless(condition, 'negative')

    One for each message: as an argument, a constexpr, it would be a part of the name
    that Triton gives the compiled function, where ``row[0]`` and ``row_0_`` are the same.
    Its name has a digest of the message: Inductor puts the kernels of a compiled function
    in one module, where the last of two functions with one name is both.
    In the module, as an ``hl.inline_triton`` snippet can take any name of the kernel's
    (``fast_expf`` has the same: ``overrides._fast_expf_function``)."""
    from .inline_triton_ops import inline_module_names
    from .reduce_ops import interpreter_hasattr

    fn = DeviceFunction.current()
    names = inline_module_names(fn)

    def reserve(name: str, key: object) -> str:
        return fn.reserve_module_helper_name(name, f"{name}_", key, source_names=names)

    stop = reserve("_helion_stop_unless", _device_check_function)
    # ``tl.device_assert`` stops a kernel in debug mode only.
    fn.codegen.ensure_module_statements(
        f"@triton.language.core.builtin\n"
        f"def {stop}(condition, message, _semantic=None):\n"
        "    _semantic.builder.create_assert(\n"
        "        _semantic.to_tensor(condition).handle, tl.constexpr(message).value)",
        generated_helpers=True,
    )
    digest = hashlib.sha256(message.encode()).hexdigest()[:16]
    check = reserve(f"_helion_device_check_{digest}", (_device_check_function, message))
    has = interpreter_hasattr(fn)
    fn.codegen.ensure_module_statements(
        f"@triton.jit\ndef {check}(condition):\n"
        f"    if tl.constexpr({has}(condition, 'handle')"
        f" and {has}(condition.handle, 'data')):\n"
        f"        assert condition, {message!r}\n"
        "    else:\n"
        f"        {stop}(condition, {message!r})",
        generated_helpers=True,
    )
    return check


@argmax_lowering.register_codegen("triton")
def codegen_argmax(ctx: LoweringContext, node: Node) -> ast.AST:
    return _triton_argreduce(ctx, node, "argmax")


@argmin_lowering.register_codegen("triton")
def codegen_argmin(ctx: LoweringContext, node: Node) -> ast.AST:
    return _triton_argreduce(ctx, node, "argmin")


@squeeze_lowering.register_codegen("triton")
@view_lowering.register_codegen("triton")
@reshape_lowering.register_codegen("triton")
def codegen_view(ctx: LoweringContext, node: Node) -> object:
    assert not node.kwargs, "view kwargs not supported"
    tensor = map_arg(node.args[0], lambda arg: _env_arg(ctx, arg))
    assert isinstance(tensor, ast.AST)
    return _viewed(ctx, tensor, node)


def _viewed(ctx: LoweringContext, tensor: ast.AST, node: Node) -> ast.AST:
    """``tensor``, which has the lanes of the shape ``viewed_shape(node)``, as ``node``.  (A
    squeeze has no such shape, and moves no element.)"""
    source, result = viewed_shape(node), [*node.meta["val"].shape]
    groups = []
    if source is not None and CompileEnvironment.current().views_in_order:
        # None: ``epilogue_subtile`` has split a slice of 64 as [2, 32] since the analysis,
        # to store the halves of its lanes, whose order is right.
        groups = regrouped_literals(source, result) or []
    if groups:
        tensor = _in_order_of_the_elements(ctx, tensor, groups, result)
    shape = ctx.cg.device_function.tile_strategy.shape_str(result)
    return expr_from_string(f"tl.reshape({{tensor}}, {shape})", tensor=tensor)


def _in_order_of_the_elements(
    ctx: LoweringContext,
    tensor: ast.AST,
    groups: list[Regrouped],
    result: list[int | torch.SymInt],
) -> ast.AST:
    """``tensor`` with the lanes of ``groups`` in the order in which a view of it as
    ``result`` holds the elements."""
    strategy = ctx.cg.device_function.tile_strategy
    # The dims of the result, but for the lanes of each group as one dim
    shape: list[str] = []
    axes: list[int] = []
    sizes: list[int | torch.SymInt] = []
    start = 0
    for group in groups:
        sizes += result[start : group.new_dims.start]
        sizes += map(to_symint, group.ahead)
        shape += strategy.shape_dims(sizes)
        axes.append(len(shape))
        shape.append(str(group.held()[0]))
        sizes = [*map(to_symint, group.behind)]
        start = group.new_dims.stop
    shape += strategy.shape_dims([*sizes, *result[start:]])
    if len(shape) == 1:
        # Gluon joins no scalars.
        shape, axes = ["1", *shape], [axis + 1 for axis in axes]
    # First those that get fewer lanes: with [16, 4 x 8] as [4 x 8, 16], twice as many as
    # either shape has could be too many for a block.
    for group, axis in sorted(
        zip(groups, axes, strict=True),
        key=lambda pair: pair[0].held()[1] / pair[0].held()[0],
    ):
        tensor = _regrouped(ctx, tensor, group, shape, axis)
        shape[axis] = str(group.held()[1])
    return tensor


def _regrouped(
    ctx: LoweringContext,
    tensor: ast.AST,
    group: Regrouped,
    shape: list[str],
    axis: int,
) -> ast.AST:
    """``tensor`` with the lanes of ``group``, the dim ``axis`` of ``shape``, in the order in
    which the result holds the elements.  Six rows as ``[2, 3]``, with row 3 in lane 4:

        view = tl.permute(tl.reshape(rows, [2, 2, 2, _BLOCK_SIZE_0]), [3, 2, 1, 0])
        view_1, view_2 = tl.split(view)
        ...
        view_13, view_14 = tl.split(view_6)
        view_15 = tl.join(view_7, view_8)
        ...
        view_21 = tl.join(view_19, view_20)
        view_22 = tl.reshape(tl.permute(view_21, [3, 2, 1, 0]), [8, _BLOCK_SIZE_0])

    ``tl.reshape(rows, [2, 4, _BLOCK_SIZE_0])`` alone would leave it in lane 3, which holds
    none of the three rows of the first half.  Such a lane takes what the last one has,
    which holds no element either: a reader that does not mask it finds what it found
    before.

    A ``tl.gather`` along one of several dims makes Triton compare every lane with every
    other one: 30 rows as ``[5, 6]``, with a tile of 1,024 in one warp, took 44 s to compile
    that way, and take 2 s this way (H100)."""
    fn = ctx.cg.device_function
    before, after = shape[:axis], shape[axis + 1 :]
    rank = len(before) + len(after)

    def named(text: str, **operands: ast.AST) -> ast.AST:
        var = fn.new_var("view")
        ctx.cg.add_statement(statement_from_string(f"{var} = {text}", **operands))
        return expr_from_string(var)

    def halves(value: ast.AST) -> list[ast.AST]:
        low, high = fn.new_var("view"), fn.new_var("view")
        text = f"{low}, {high} = tl.split({{value}})"
        ctx.cg.add_statement(statement_from_string(text, value=value))
        return [expr_from_string(low), expr_from_string(high)]

    # The bits of a lane as dims behind all others, the highest last: it splits first.
    levels, new_levels = (lanes.bit_length() - 1 for lanes in group.held())
    bits = [*range(axis + levels - 1, axis - 1, -1)]
    others = [*range(axis), *range(axis + levels, rank + levels)]
    split = ", ".join([*before, *["2"] * levels, *after])
    bits_last = f"tl.permute(tl.reshape({{tensor}}, [{split}]), {[*others, *bits]})"
    pieces = [named(bits_last, tensor=tensor)]
    for _ in range(levels):
        pieces = [half for piece in pieces for half in halves(piece)]
    joined = [pieces[lane] for lane in group.lanes()]
    while len(joined) > 1:
        joined = [
            named("tl.join({low}, {high})", low=low, high=high)
            for low, high in zip(joined[::2], joined[1::2], strict=True)
        ]
    # The bits of a new lane are behind all others now, the lowest first.
    new_bits = [*range(rank + new_levels - 1, rank - 1, -1)]
    back = [*range(axis), *new_bits, *range(axis, rank)]
    new_shape = ", ".join([*before, str(group.held()[1]), *after])
    return named(
        f"tl.reshape(tl.permute({{value}}, {back}), [{new_shape}])", value=joined[0]
    )


@view_dtype_lowering.register_codegen("triton")
def codegen_view_dtype(ctx: LoweringContext, node: Node) -> object:
    """Generate tl.cast with bitcast=True for dtype reinterpretation."""
    tensor = map_arg(node.args[0], lambda arg: _env_arg(ctx, arg))
    assert isinstance(tensor, ast.AST)
    target_dtype = node.args[1]
    assert isinstance(target_dtype, torch.dtype)
    return expr_from_string(
        f"tl.cast({{tensor}}, {triton_type(target_dtype)}, bitcast=True)",
        tensor=tensor,
    )


@permute_lowering.register_codegen("triton")
def codegen_permute(ctx: LoweringContext, node: Node) -> object:
    assert not node.kwargs, "getitem kwargs not supported"
    tensor, dims = map_arg(node.args, lambda arg: _env_arg(ctx, arg))
    assert isinstance(tensor, ast.AST)
    # pyrefly: ignore [not-iterable]
    dims = [*dims]
    assert {*dims} == {*range(len(dims))}, dims
    if node in ctx.cg.device_function.load_folded_permutes:
        # The load emitted the tile transposed (transposed_dot_loads).
        return tensor
    input_node = node.args[0]
    assert isinstance(input_node, Node)
    input_val = input_node.meta["val"]
    assert isinstance(input_val, torch.Tensor)
    physical_rank = len(
        ctx.cg.device_function.tile_strategy.physical_dims(input_val.shape)
    )
    if physical_rank != len(dims):
        raise exc.InvalidConfig(
            "torch.permute does not support rank-compacted tile inputs. "
            "Disable flatten_loops for the affected tile axes."
        )
    return expr_from_string(
        f"tl.permute({{tensor}}, {dims!r})",
        tensor=tensor,
    )


def _cat_masked_value(node: Node) -> float | bool | None:
    """A cat's masked value: its inputs' where they all have the same."""
    values = {
        cached_masked_value(source)
        for source in node.all_input_nodes
        if isinstance(source.meta["val"], torch.Tensor)
    }
    return values.pop() if len(values) == 1 else None


# ``torch.cat`` (``TritonBackend.pre_inductor_lowering``): a dot reading a cat of
# loaded boxes reads them from one ring slot (``gluon_ring``); elsewhere the cat
# joins its inputs in registers.
cat_lowering = AtenLowering(
    target=torch.ops.aten.cat.default, masked_value_fn=_cat_masked_value
)


@cat_lowering.register_codegen("triton")
def codegen_cat(ctx: LoweringContext, node: Node) -> object:
    """A cat of 2^k tensors of one shape: their tl.join tree (input ``i``'s
    bits on the joined axes, its lowest last), those axes moved ahead of the
    cat's dim, highest first, and merged into it."""
    tensors = node.args[0]
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
    assert isinstance(tensors, (list, tuple)) and isinstance(dim, int)
    output_val = node.meta["val"]
    assert isinstance(output_val, torch.Tensor)
    dim %= output_val.ndim
    sources = [cast("Node", t) for t in tensors]
    env = CompileEnvironment.current()
    first = [*sources[0].meta["val"].shape]
    same = all(
        len(shape := [*t.meta["val"].shape]) == len(first)
        and all(starmap(env.known_equal, zip(shape, first, strict=True)))
        for t in sources
    )
    if not same or len(sources).bit_count() != 1:
        raise exc.BackendUnsupported(
            "triton",
            "torch.cat of tensors of different shapes, or of a number of them "
            "that is not a power of two",
        )
    backend = env.backend
    values = []
    for source in sources:
        value = cast("ast.AST", ctx.env[source])
        if source.meta["val"].dtype != output_val.dtype:
            value = integer_float_operand(
                value, source.meta["val"], output_val.dtype, node
            )
            value = backend.cast_ast(value, output_val.dtype)
        values.append(value)
    if len(values) == 1:
        return values[0]
    tile_strategy = ctx.cg.device_function.tile_strategy
    input_dims = tile_strategy.physical_dims(sources[0].meta["val"].shape)
    output_dims = tile_strategy.physical_dims(output_val.shape)
    axis = next((i for i, dims in enumerate(output_dims) if dims == [dim]), None)
    if axis is None or input_dims.index([dim]) != axis:
        raise exc.InvalidConfig(
            "torch.cat requires its dim to be one physical dimension. Disable "
            "flatten_loops for the affected tile axes."
        )
    rank = len(output_dims)
    levels = 0
    while len(values) > 1:
        joined = []
        for low, high in zip(values[::2], values[1::2], strict=True):
            var = ctx.cg.device_function.new_var("cat_join")
            ctx.cg.add_statement(
                statement_from_string(
                    f"{var} = tl.join({{low}}, {{high}})", low=low, high=high
                )
            )
            joined.append(expr_from_string(var))
        values = joined
        levels += 1
    order = [
        *range(axis),
        *range(rank + levels - 1, rank - 1, -1),
        *range(axis, rank),
    ]
    # Two inputs of three rows are in the lanes 0 to 2 and 4 to 6.
    lanes = expr_from_string(f"tl.permute({{x}}, {order})", x=values[0])
    return _viewed(ctx, lanes, node)


@stack_lowering.register_codegen("triton")
def codegen_stack(ctx: LoweringContext, node: Node) -> object:
    tensors = node.args[0]
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)

    assert isinstance(tensors, (list, tuple))
    n = len(tensors)

    if n == 0:
        raise ValueError("Cannot stack empty tensor list")

    # A rolled stack selects the rows at roffset + local in this chunk.
    if (block := node.meta.get("rolled_stack")) is not None:
        idx = ctx.cg.rolled_reduction_index_var(
            CompileEnvironment.current().block_sizes[block].var
        )
        assert idx is not None
    else:
        idx = ctx.cg.device_function.new_var("stack_idx")
        ctx.cg.add_statement(
            statement_from_string(f"{idx} = tl.arange(0, {next_power_of_2(n)})")
        )

    # Map the logical stack axis to its position after tile compaction.
    input_node = tensors[0]
    assert isinstance(input_node, Node)
    input_val = input_node.meta["val"]
    assert isinstance(input_val, torch.Tensor)
    output_val = node.meta["val"]
    assert isinstance(output_val, torch.Tensor)
    assert isinstance(dim, int)
    logical_rank = input_val.ndim
    if dim < 0:
        dim += logical_rank + 1
    tile_strategy = ctx.cg.device_function.tile_strategy
    input_dims = tile_strategy.physical_dims(input_val.shape)
    output_dims = tile_strategy.physical_dims(output_val.shape)
    new_axes = [axis for axis, dims in enumerate(output_dims) if dims == [dim]]
    shifted_input = [
        [index if index < dim else index + 1 for index in dims] for dims in input_dims
    ]
    remaining_output = [
        dims for axis, dims in enumerate(output_dims) if axis not in new_axes
    ]
    if len(new_axes) != 1 or remaining_output != shifted_input:
        raise exc.InvalidConfig(
            "torch.stack requires a stack axis representable by one physical "
            "dimension. Disable flatten_loops for the affected tile axes."
        )
    stack_dim = new_axes[0]
    bidx = ctx.cg.device_function.new_var("broadcast_idx")
    pattern = (
        "["
        + ", ".join(
            ["None"] * stack_dim + [":"] + ["None"] * (len(output_dims) - stack_dim - 1)
        )
        + "]"
    )
    ctx.cg.add_statement(statement_from_string(f"{bidx} = {idx}{pattern}"))

    # PyTorch rounds a large integer through fp32 on conversion to bf16.
    # Select in fp32 before the final conversion: adjacent casts can be
    # folded into one directly rounded integer-to-bf16 instruction.
    selection_dtype = output_val.dtype
    if selection_dtype is torch.bfloat16 and any(
        isinstance(source, Node) and source.meta["val"].dtype in WIDE_INTEGERS
        for source in tensors
    ):
        selection_dtype = torch.float32
    expanded = [ctx.cg.device_function.new_var(f"expanded_{i}") for i in range(n)]
    for var, source in zip(expanded, tensors, strict=True):
        assert isinstance(source, Node)
        tensor_ast = cast("ast.AST", ctx.env[source])
        source_dtype = source.meta["val"].dtype
        if source_dtype in (torch.float16, torch.bfloat16):
            # A half-precision tensor division can still be held as fp32.
            # Materialize the operand's declared value before promoting it.
            tensor_ast = CompileEnvironment.current().backend.cast_ast(
                tensor_ast, source_dtype
            )
        if source_dtype != selection_dtype:
            # tl.where's arm promotion can differ from the traced stack dtype.
            tensor_ast = CompileEnvironment.current().backend.cast_ast(
                tensor_ast, selection_dtype
            )
        ctx.cg.add_statement(
            statement_from_string(
                f"{var} = tl.expand_dims({{t}}, {stack_dim})", t=tensor_ast
            )
        )

    # Initialize result with zeros
    result = ctx.cg.device_function.new_var("stacked_result")
    ctx.cg.add_statement(
        statement_from_string(f"{result} = tl.zeros_like({expanded[0]})")
    )

    # Select each tensor using masks
    for i in range(n):
        mask = ctx.cg.device_function.new_var(f"mask_{i}")
        ctx.cg.add_statement(statement_from_string(f"{mask} = {bidx} == {i}"))
        ctx.cg.add_statement(
            statement_from_string(
                f"{result} = tl.where({mask}, {expanded[i]}, {result})"
            )
        )

    value = expr_from_string(result)
    return (
        value
        if selection_dtype == output_val.dtype
        else CompileEnvironment.current().backend.cast_ast(value, output_val.dtype)
    )


@expand_lowering.register_codegen("triton")
def codegen_expand(ctx: LoweringContext, node: Node) -> object:
    assert not node.kwargs, "expand kwargs not supported"
    tensor, _ = map_arg(node.args, lambda arg: _env_arg(ctx, arg))
    assert isinstance(tensor, ast.AST)
    val = node.meta["val"]
    assert isinstance(val, torch.Tensor)
    shape = [*val.size()]
    source = node.args[0]
    assert isinstance(source, Node)
    input_val = source.meta["val"]
    if CompileEnvironment.current().logical_widths:
        # A physical no-op can still expand a logical singleton. Repeat
        # its first value before exposing the other lanes to consumers.
        widths = {}
        for axis, size in enumerate(input_val.shape):
            target = shape[axis + len(shape) - input_val.ndim]
            if isinstance(size, int) and isinstance(target, int) and size != target:
                width = broadcast_width(size, target, ctx.cg.device_function.config)
                if width is not None:
                    widths[axis] = width
        tensor = broadcast_selected_singletons(
            ctx.cg, source, tensor, node, widths=widths
        )
    if input_val.ndim != len(shape):
        tile_strategy = ctx.cg.device_function.tile_strategy
        broadcasting = tile_strategy.broadcast_expand_dims(
            tuple(input_val.shape), tuple(shape)
        )
        if broadcasting:
            tensor = expr_from_string(
                f"{{tensor}}[{', '.join(broadcasting)}]", tensor=tensor
            )
    shape_str = ctx.cg.device_function.tile_strategy.shape_str(shape)
    return expr_from_string(
        f"tl.broadcast_to({{tensor}}, {shape_str})",
        tensor=tensor,
    )


def reduce_3d_dot(ctx: LoweringContext, node: Node, with_acc: bool) -> ast.AST:
    acc = None
    acc_node: Node | None = None
    if with_acc:
        acc, lhs, rhs = map_arg(node.args, lambda arg: _env_arg(ctx, arg))
        assert isinstance(acc, ast.AST)
        assert isinstance(node.args[0], Node)
        acc_node = node.args[0]
        lhs_node = node.args[1]
        rhs_node = node.args[2]
    else:
        lhs, rhs = map_arg(node.args, lambda arg: _env_arg(ctx, arg))
        lhs_node = node.args[0]
        rhs_node = node.args[1]
    assert isinstance(lhs, ast.AST)
    assert isinstance(rhs, ast.AST)
    assert isinstance(lhs_node, Node)
    assert isinstance(rhs_node, Node)

    # Check if inputs are FP8 - if so, redirect user to hl.dot()
    lhs_dtype = lhs_node.meta["val"].dtype
    rhs_dtype = rhs_node.meta["val"].dtype
    acc_dtype_meta: torch.dtype | None = None
    if with_acc:
        assert acc_node is not None
        assert isinstance(acc_node, Node)
        acc_dtype_meta = acc_node.meta["val"].dtype
    if lhs_dtype in [torch.float8_e4m3fn, torch.float8_e5m2] and rhs_dtype in [
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    ]:
        raise NotImplementedError(
            "FP8 GEMM via torch API is not supported yet. Please use hl.dot() instead."
        )

    lhs_shape = list(lhs_node.meta["val"].size())
    rhs_shape = list(rhs_node.meta["val"].size())
    acc_shape = (
        list(acc_node.meta["val"].size())
        if (with_acc and acc_node is not None)
        else None
    )

    # Extract expected output dtype from FX node to match PyTorch eager mode behavior
    out_dtype: torch.dtype | None = None
    if "val" in node.meta and isinstance(node.meta["val"], torch.Tensor):
        out_dtype = node.meta["val"].dtype

    return emit_tl_dot_with_padding(
        lhs,
        rhs,
        acc if with_acc else None,
        lhs_dtype,
        rhs_dtype,
        acc_dtype=acc_dtype_meta if with_acc else None,
        out_dtype=out_dtype,
        lhs_shape=lhs_shape,
        rhs_shape=rhs_shape,
        acc_shape=acc_shape,
        lhs_fx_node=lhs_node,
    )


@bmm_lowering.register_codegen("triton")
@mm_lowering.register_codegen("triton")
def codegen_mm(ctx: LoweringContext, node: Node) -> ast.AST:
    assert not node.kwargs, "matmul kwargs not supported"

    return reduce_3d_dot(ctx, node, False)


@addmm_lowering.register_codegen("triton")
def codegen_addmm(ctx: LoweringContext, node: Node) -> ast.AST:
    assert not node.kwargs, "addmm kwargs not supported"
    return reduce_3d_dot(ctx, node, True)


@baddbmm_lowering.register_codegen("triton")
def codegen_baddbmm(ctx: LoweringContext, node: Node) -> ast.AST:
    assert not node.kwargs, "baddbmm kwargs not supported"
    return reduce_3d_dot(ctx, node, True)


def _triton_iota_expr(
    ctx: LoweringContext,
    *,
    length_arg: object,
    start: object = 0,
    step: object = 1,
    dtype: torch.dtype | None = None,
) -> object:
    from ..generate_ast import GenerateAST

    dtype = dtype or CompileEnvironment.current().index_dtype
    assert isinstance(dtype, torch.dtype)

    # FX scalar nodes can retain expressions derived entirely from tunable
    # block sizes. Resolve only those proven config constants here: their
    # ordinary scalar rendering may be a runtime host argument, whereas arange
    # requires a power-of-two compile-time extent. Keep the logical expression
    # intact elsewhere so loads, stores and reductions retain their tail masks.
    length = length_arg.meta["val"] if isinstance(length_arg, Node) else length_arg
    env = CompileEnvironment.current()
    block_id = ctx.cg.range_reduction_block(length)
    expr: str | None = None
    reused_coordinate = False
    if block_id is not None:
        assert isinstance(ctx.cg, GenerateAST)
        # A full-axis iota shares the reduction's physical tile and logical
        # coordinate. Reusing that coordinate preserves both padded constexpr
        # capacity and the offset of a rolled reduction's later tiles.
        expr = ctx.cg.index_var(block_id)
        reused_coordinate = True
    elif isinstance(length, torch.SymInt):
        expression = _symint_sympy_expr(length)
        block_symbols, runtime_symbols = find_block_size_symbols(expression)
        replacements: dict[sympy.Basic, sympy.Basic] = {}
        if not runtime_symbols:
            for symbol, block_id in block_symbols.items():
                if env.block_sizes[block_id].reduction:
                    break
                value = ctx.cg.device_function.resolved_block_size(block_id)
                if not isinstance(value, int):
                    break
                if expression == symbol and value == next_power_of_2(value):
                    # A direct block extent already has a constexpr argument,
                    # which can also be used outside a hl.tile loop.
                    block_var = ctx.cg.device_function.block_size_var(
                        env.canonical_block_id(block_id)
                    )
                    assert block_var is not None
                    expr = f"tl.arange(0, {block_var})"
                    break
                replacements[symbol] = sympy.Integer(value)
            else:
                resolved = expression.xreplace(replacements)
                if isinstance(resolved, sympy.Integer):
                    length = int(resolved)

    if expr is None:
        # Pad literal and config-derived non-power-of-two lengths alike.
        length_expr = "{length}"
        if isinstance(length, int):
            length_expr = str(next_power_of_2(length))
        expr = f"tl.arange(0, {length_expr})"
    start_expr = "{start}"
    step_expr = "{step}"
    if dtype in (torch.uint32, torch.int64, torch.uint64) and (start != 0 or step != 1):
        # tl.arange starts in int32. Type the operands explicitly so an
        # unsigned 64-bit lane also accepts negative starts and strides.
        # Accumulate uint32 coordinates in int64: Triton debug mode checks
        # each narrow intermediate, even if the final coordinate fits.
        accumulator_dtype = torch.int64 if dtype == torch.uint32 else dtype
        arithmetic_type = triton_type(accumulator_dtype)
        expr = f"({expr}).to({arithmetic_type})"
        start_expr = f"tl.cast({{start}}, {arithmetic_type})"
        step_expr = f"tl.cast({{step}}, {arithmetic_type})"
    if step != 1:
        expr = f"{step_expr} * {expr}"
    if start != 0:
        expr = f"{start_expr} + {expr}"
    if reused_coordinate or dtype != torch.int32:
        expr = f"({expr}).to({triton_type(dtype)})"
    return expr_from_string(
        expr,
        start=ctx.to_ast(start),
        step=ctx.to_ast(step),
        length=ctx.to_ast(length_arg),
    )


@iota_lowering.register_codegen("triton")
def codegen_iota(ctx: LoweringContext, node: Node) -> object:
    """Generate tl.arange for torch.ops.prims.iota.default operations with automatic power-of-2 padding."""
    return _triton_iota_expr(
        ctx,
        length_arg=node.args[0],
        start=node.kwargs.get("start", 0),
        step=node.kwargs.get("step", 1),
        dtype=_node_dtype_kwarg(node),
    )


@arange_default_lowering.register_codegen("triton")
def codegen_arange_default(ctx: LoweringContext, node: Node) -> object:
    return _triton_iota_expr(
        ctx,
        length_arg=node.args[0],
        dtype=_node_dtype_kwarg(node),
    )


@sort_lowering.register_codegen("triton")
def codegen_sort(ctx: LoweringContext, node: Node) -> object:
    """Generate torch.sort(input, dim=-1, descending=False).

    Returns (values, indices), with indices None when they are unused. The
    order is stable: equal elements keep their input order, NaNs order above
    infinity (last ascending, first descending) and signed zeros compare
    equal, as in eager, and the values keep the selected elements' bits. A
    sort whose indices go unused orders -0.0 below +0.0 and NaNs among
    themselves by their bits instead, unless ``stable=True`` asks for the
    input order. The lanes that pad the sorted dim to a power of two, or past
    the end of a partial tile, hold no element and reach no output.

    Note: tl.sort only works on the last dimension currently.
    """
    tensor = map_arg(node.args[0], lambda arg: _env_arg(ctx, arg))
    assert isinstance(tensor, ast.AST)

    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", -1)
    descending = (
        node.args[2] if len(node.args) > 2 else node.kwargs.get("descending", False)
    )

    assert isinstance(dim, int), f"sort dim must be int, got {type(dim)}"
    assert isinstance(descending, bool), (
        f"sort descending must be bool, got {type(descending)}"
    )

    # Get the input tensor shape info
    input_val = node.args[0]
    assert isinstance(input_val, Node)
    input_tensor = input_val.meta["val"]
    ndim = input_tensor.ndim

    # Normalize negative dim
    if dim < 0:
        dim = ndim + dim

    # tl.sort only supports sorting on the last dimension
    assert dim == ndim - 1, (
        f"tl.sort only supports sorting on last dimension, got dim={dim}"
    )
    return _codegen_selection(ctx, node, tensor, input_tensor, None, descending)


@gather_lowering.register_codegen("triton")
def codegen_gather(ctx: LoweringContext, node: Node) -> object:
    """Generate gather implementation using tl.gather.

    torch.gather(input, dim, index) gathers values along dim using index.
    Both input and index must be already-loaded tiles (not host tensors).
    Uses Triton's tl.gather for the actual gather operation.
    """
    # Validate arguments
    assert not node.kwargs, "gather does not support keyword arguments"
    assert len(node.args) == 3, f"gather expects 3 arguments, got {len(node.args)}"

    input_node = node.args[0]
    dim = node.args[1]
    index_node = node.args[2]

    assert isinstance(input_node, Node), "gather input must be a Node"
    assert isinstance(dim, int), f"gather dim must be int, got {type(dim)}"
    assert isinstance(index_node, Node), "gather index must be a Node"

    input_tensor = input_node.meta["val"]

    # Validate that input is a tensor
    assert isinstance(input_tensor, torch.Tensor), (
        f"gather input must be a tensor, got {type(input_tensor)}"
    )

    ndim = input_tensor.ndim

    # Normalize negative dim
    if dim < 0:
        dim = ndim + dim

    # Validate dim is in range
    assert 0 <= dim < ndim, (
        f"gather dim {dim} out of range for tensor with {ndim} dimensions"
    )

    fn = ctx.cg.device_function

    # Get the input and index AST nodes
    input_ast_raw = _env_arg(ctx, input_node)
    assert isinstance(input_ast_raw, ast.AST)
    input_ast = input_ast_raw

    index_ast_raw = _env_arg(ctx, index_node)
    assert isinstance(index_ast_raw, ast.AST)
    index_ast = index_ast_raw

    result_var = fn.new_var("gather_result")

    axis = fn.tile_strategy.physical_dim([*input_tensor.size()], dim)
    ctx.cg.add_statement(
        statement_from_string(
            f"{result_var} = tl.gather({{input}}, {{index}}.to(tl.int32), axis={axis})",
            input=input_ast,
            index=index_ast,
        )
    )

    return expr_from_string(result_var)


@topk_lowering.register_codegen("triton")
def codegen_topk(ctx: LoweringContext, node: Node) -> object:
    """Generate torch.topk(input, k, dim=-1, largest=True, sorted=True).

    Returns (values, indices), ordered as codegen_sort orders them; the
    selection is always sorted. tl.topk takes a power-of-two k, so the results
    hold next_power_of_2(k) slots, of which only the first k are stored.

    Note: tl.topk/tl.sort only works on the last dimension currently.
    See: https://github.com/triton-lang/triton/blob/main/python/triton/language/standard.py
    """
    tensor = map_arg(node.args[0], lambda arg: _env_arg(ctx, arg))
    assert isinstance(tensor, ast.AST)

    k = node.args[1]
    assert isinstance(k, int), f"topk k must be int, got {type(k)}"

    dim = node.args[2] if len(node.args) > 2 else node.kwargs.get("dim", -1)
    largest = node.args[3] if len(node.args) > 3 else node.kwargs.get("largest", True)
    # sorted arg (node.args[4]) is ignored - tl.topk always returns sorted

    assert isinstance(dim, int), f"topk dim must be int, got {type(dim)}"
    assert isinstance(largest, bool), f"topk largest must be bool, got {type(largest)}"

    # Get the input tensor shape info
    input_val = node.args[0]
    assert isinstance(input_val, Node)
    input_tensor = input_val.meta["val"]
    ndim = input_tensor.ndim

    # Normalize negative dim
    if dim < 0:
        dim = ndim + dim

    # tl.topk only supports sorting on the last dimension
    assert dim == ndim - 1, f"tl.topk only supports the last dimension, got dim={dim}"
    return _codegen_selection(
        ctx, node, tensor, input_tensor, next_power_of_2(k), largest
    )


def _codegen_selection(
    ctx: LoweringContext,
    node: Node,
    tensor: ast.AST,
    input_tensor: torch.Tensor,
    k: int | None,
    largest: bool,
) -> tuple[ast.AST, ast.AST | None]:
    """Sort the last dim (k is None) or select its k largest or smallest.

    The lanes outside the elements (_selection_valid) select after every
    element. Values of up to 32 bits select value/index keys
    (_codegen_packed_selection) and 64-bit values select by ranks
    (_codegen_rank_selection), except where the indices go unused, a float
    sort is not asked to be stable, and the values have an image that orders
    them alone (_emit_image_selection, see below).
    """
    ndim = _selection_rank(ctx, input_tensor)
    indices_used = any(
        user.target is getitem and user.args[1] == 1 for user in node.users
    )
    # ``torch.sort(..., stable=True)`` keeps equal elements in their input
    # order, which the two zeros and NaNs of different bits show in the
    # values alone: a float orders by the keys then, not by an image of its
    # bits. Equal integers are the same bits, so their image is stable.
    keep_input_order = indices_used or (
        input_tensor.dtype.is_floating_point
        and node.target is torch.ops.aten.sort.stable
        and node.kwargs.get("stable") is True
    )

    def emit(source: str) -> None:
        ctx.cg.add_statement(statement_from_string(source, tensor=tensor))

    fn = ctx.cg.device_function
    dtype = input_tensor.dtype
    prefix = "sort" if k is None else "topk"
    index = fn.new_var(f"{prefix}_index")
    valid = fn.new_var(f"{prefix}_valid")
    emit(f"{index} = tl.arange(0, {{tensor}}.shape[-1])")
    emit(f"{valid} = {_selection_valid(fn, list(input_tensor.shape), index, ndim)}")
    # Integers, 64-bit values and the sorts of floats with a bit-exact image
    # order those images when the indices go unused. A floating top-k of up
    # to 32 bits keeps its value/index keys and gathers its k outputs, as the
    # GB300 sort-or-topk dispatch (_keys_selection_source) was measured on
    # those keys. float8 has no bit-exact image.
    if not keep_input_order and (
        not dtype.is_floating_point
        or (dtype in _INFINITY_BITS and (k is None or dtype.itemsize == 8))
    ):
        width = 64 if dtype.itemsize == 8 else 32
        values = _emit_image_selection(
            emit, fn, dtype, width, valid, k, largest, prefix
        )
        return expr_from_string(values), None
    selection = (
        _codegen_packed_selection if dtype.itemsize <= 4 else _codegen_rank_selection
    )
    values, indices = selection(emit, fn, dtype, k, largest, ndim, prefix, index, valid)
    if not indices_used:
        return expr_from_string(values), None
    return expr_from_string(values), expr_from_string(indices)


def _selection_rank(ctx: LoweringContext, input_tensor: torch.Tensor) -> int:
    """The rank of the emitted value a sort or top-k orders along its last dim.

    flatten_loops makes a multi-dim tile one dimension of the value;
    ``physical_dim`` refuses ordering along a dim of it, which would run
    across the whole tile.
    """
    tile_strategy = ctx.cg.device_function.tile_strategy
    last = input_tensor.ndim - 1
    return tile_strategy.physical_dim([*input_tensor.size()], last) + 1


def _last_dim_index(ndim: int) -> str:
    """The subscript placing a 1-D tensor along the last of ``ndim`` dims."""
    return "[" + ", ".join(["None"] * (ndim - 1) + [":"]) + "]"


def _selection_valid(
    fn: DeviceFunction, shape: list[int | torch.SymInt], index: str, ndim: int
) -> str:
    """The lanes of a selection input that hold elements.

    They lie inside the selected dim's logical extent, which its reduction
    block pads to a power of two, and inside the live masks of the tiled dims
    (_tile_mask_expr), such as the tail of a partial tile.
    """
    env = CompileEnvironment.current()
    axis = env.resolve_block_id(shape[-1])
    logical = (
        env.block_sizes[axis].numel
        if axis is not None and env.block_sizes[axis].reduction
        else shape[-1]
    )
    valid = f"({index}{_last_dim_index(ndim)} < {fn.literal_expr(logical)})"
    tiles = _tile_mask_expr(fn, shape, operand="{tensor}")
    return valid if tiles is None else f"{valid} & {tiles}"


def _emit_image_selection(
    emit: Callable[[str], None],
    fn: DeviceFunction,
    dtype: torch.dtype,
    width: int,
    valid: str,
    k: int | None,
    largest: bool,
    prefix: str,
) -> str:
    """Sort (k is None) or select the ``width``-bit images of ``{tensor}``
    (_emit_ordered_image) alone, and return the variable holding the values
    they decode to, bit for bit.

    Ties need no order, so the lanes outside ``valid`` only have to select no
    earlier than the elements: they take the image that selects last. -0.0
    orders below +0.0, and NaNs order among themselves by their bits.
    """
    image = fn.new_var(f"{prefix}_image")
    selected = fn.new_var(f"{prefix}_selected")
    values = fn.new_var(f"{prefix}_values")
    _emit_ordered_image(emit, fn, dtype, width, image)
    invalid = 0 if largest else (1 << width) - 1
    emit(
        f"{image} = tl.where({valid}, {image}, tl.full([], {invalid:#x}, tl.uint{width}))"
    )
    emit(f"{selected} = {_selection(image, width, k, largest)}")
    _emit_ordered_value(emit, fn, dtype, width, selected, values)
    return values


def _codegen_packed_selection(
    emit: Callable[[str], None],
    fn: DeviceFunction,
    dtype: torch.dtype,
    k: int | None,
    largest: bool,
    ndim: int,
    prefix: str,
    index: str,
    valid: str,
) -> tuple[str, str]:
    """Sort (k is None) or select ordered value/index keys of values of up to
    32 bits, without quadratic rank tensors, and return the variables holding
    the values and the indices.

    A key holds a 32-bit image of the value that orders like torch compares
    it (_emit_canonical_image) above the element's index. Equal values select
    the lowest original index first in either direction. The lanes outside
    ``valid`` take the key that selects last, behind an element equal to an
    infinity or a NaN too. Floating values are read at the selected indices
    (_emit_values_at), preserving signed zeros and NaN payload bits; integer
    values are decoded from their keys.
    """
    suffix = _last_dim_index(ndim)
    ordered = fn.new_var(f"{prefix}_ordered")
    keys = fn.new_var(f"{prefix}_keys")
    selected = fn.new_var(f"{prefix}_selected")
    indices = fn.new_var(f"{prefix}_indices")
    values = fn.new_var(f"{prefix}_values")
    _emit_canonical_image(emit, fn, dtype, 32, ordered)
    position = f"{index}.to(tl.uint32)"
    tie = f"({position} ^ 0xffffffff)" if largest else position
    emit(f"{keys} = ({ordered}.to(tl.uint64) << 32) | {tie}{suffix}.to(tl.uint64)")
    invalid = "0" if largest else "0xffffffffffffffff"
    emit(f"{keys} = tl.where({valid}, {keys}, tl.full([], {invalid}, tl.uint64))")
    emit(_keys_selection_source(fn, keys, selected, k, largest, ndim))
    decoded = f"{selected}.to(tl.uint32)"
    if largest:
        decoded = f"({decoded} ^ 0xffffffff)"
    emit(f"{indices} = ({decoded}).to(tl.int64)")
    if not dtype.is_floating_point:
        # Integer and bool keys hold their values exactly.
        image = f"({selected} >> 32).to(tl.uint32)"
        _emit_ordered_value(emit, fn, dtype, 32, image, values)
    else:
        _emit_values_at(emit, fn, dtype, prefix, index, indices, k, ndim, values)
    return values, indices


# Infinity's bits in the IEEE formats whose ordered images keep every bit.
_INFINITY_BITS = {
    torch.float16: 0x7C00,
    torch.bfloat16: 0x7F80,
    torch.float32: 0x7F800000,
    torch.float64: 0x7FF0000000000000,
}


def _float_layout(dtype: torch.dtype) -> tuple[int, int, int]:
    """The width, sign bit and rotation of a float's ordered image.

    Offset binary (the sign bit flipped, or every bit of a negative value)
    orders bit patterns like their values, but puts the negative NaNs below
    -inf. Rotating it down by their count moves them above the positive NaNs,
    so every NaN orders above infinity and each pattern keeps its own image.
    """
    width = dtype.itemsize * 8
    sign = 1 << (width - 1)
    return width, sign, sign - 1 - _INFINITY_BITS[dtype]


def _emit_ordered_image(
    emit: Callable[[str], None],
    fn: DeviceFunction,
    dtype: torch.dtype,
    width: int,
    image: str,
) -> None:
    """Assign ``image`` an unsigned ``width``-bit image of ``{tensor}`` that
    orders like its values and decodes back to them bit for bit
    (_emit_ordered_value).

    Integers and bools widen. A float images its own bits (_float_layout)
    after a cast to its dtype, which rounds a value a producer kept in FP32
    as the store would; converting FP16 to FP32 would make every NaN one
    quiet NaN on GPUs.
    """
    key = f"tl.uint{width}"
    if not dtype.is_floating_point:
        if dtype.is_signed:
            emit(
                f"{image} = {{tensor}}.to(tl.int{width}).to({key}, bitcast=True) ^ {1 << (width - 1):#x}"
            )
        else:
            emit(f"{image} = {{tensor}}.to({key})")
        return
    bit_width, sign, rotation = _float_layout(dtype)
    ones = (1 << bit_width) - 1
    bits = fn.new_var("ordered_bits")
    widen = f".to({key})" if bit_width < width else ""
    emit(
        f"{bits} = {{tensor}}.to({triton_type(dtype)}).to(tl.uint{bit_width}, bitcast=True){widen}"
    )
    rotated = f"tl.where(({bits} & {sign:#x}) != 0, {bits} ^ {ones:#x}, {bits} ^ {sign:#x}) - {rotation:#x}"
    if bit_width < width:
        rotated = f"({rotated}) & {ones:#x}"
    emit(f"{image} = {rotated}")


def _emit_ordered_value(
    emit: Callable[[str], None],
    fn: DeviceFunction,
    dtype: torch.dtype,
    width: int,
    image: str,
    values: str,
) -> None:
    """Assign ``values`` the elements whose _emit_ordered_image is ``image``."""
    if not dtype.is_floating_point:
        if dtype.is_signed:
            image = f"({image} ^ {1 << (width - 1):#x}).to(tl.int{width}, bitcast=True)"
        emit(f"{values} = {image}.to({triton_type(dtype)})")
        return
    bit_width, sign, rotation = _float_layout(dtype)
    ones = (1 << bit_width) - 1
    unrotated = fn.new_var("ordered_image")
    source = f"{image} + {rotation:#x}"
    if bit_width < width:
        source = f"({source}) & {ones:#x}"
    emit(f"{unrotated} = {source}")
    bits = f"tl.where(({unrotated} & {sign:#x}) != 0, {unrotated} ^ {sign:#x}, {unrotated} ^ {ones:#x})"
    if bit_width < width:
        bits += f".to(tl.uint{bit_width})"
    emit(f"{values} = {bits}.to({triton_type(dtype)}, bitcast=True)")


def _emit_canonical_image(
    emit: Callable[[str], None],
    fn: DeviceFunction,
    dtype: torch.dtype,
    width: int,
    image: str,
) -> None:
    """Assign ``image`` an unsigned ``width``-bit image of ``{tensor}`` that
    orders like torch compares its values: every NaN equal and above
    infinity, and the two zeros equal, so that an index breaks their ties.

    Integers and bools take their ordered images (_emit_ordered_image). A
    float is cast to its dtype first, which rounds a value a producer kept
    in FP32 as the store would, then images the bits of its exact
    ``width``-bit float form in offset binary.
    """
    if not dtype.is_floating_point:
        _emit_ordered_image(emit, fn, dtype, width, image)
        return
    form = {32: torch.float32, 64: torch.float64}[width]
    sign = 1 << (width - 1)
    ones = (1 << width) - 1
    cast = f".to({triton_type(dtype)})"
    if dtype != form:
        cast += f".to({triton_type(form)})"
    bits = fn.new_var("canonical_bits")
    emit(f"{bits} = {{tensor}}{cast}.to(tl.uint{width}, bitcast=True)")
    emit(f"{bits} = tl.where(({bits} & {sign - 1:#x}) == 0, 0, {bits})")
    emit(
        f"{image} = tl.where(({bits} & {sign:#x}) != 0, {bits} ^ {ones:#x}, {bits} ^ {sign:#x})"
    )
    emit(
        f"{image} = tl.where(({bits} & {sign - 1:#x}) > {_INFINITY_BITS[form]:#x}, {ones:#x}, {image})"
    )


def _selection(keys: str, width: int, k: int | None, largest: bool) -> str:
    """The expression sorting the unsigned ``width``-bit ``keys`` along their
    last dim (k is None) or selecting their k largest or smallest, in order."""
    if k is None:
        return f"tl.sort({keys}, descending={largest!r})"
    if largest:
        return f"tl.topk({keys}, {k})"
    # Older supported Triton versions only provide descending topk; the
    # largest complements are the smallest keys.  The complement is an xor
    # with all ones: ``~`` of an unsigned tensor overflows in the interpreter
    # of Triton 3.7 (it fills -1 into the unsigned dtype).
    ones = (1 << width) - 1
    return f"tl.topk({keys} ^ {ones:#x}, {k}) ^ {ones:#x}"


def _keys_selection_source(
    fn: DeviceFunction,
    keys: str,
    selected: str,
    k: int | None,
    largest: bool,
    ndim: int,
) -> str:
    """The statements assigning ``selected`` the _selection of packed
    value/index keys, which sorts rather than tl.topk where GB300 measured
    that faster."""
    env = CompileEnvironment.current()
    statement = f"{selected} = {_selection(keys, 64, k, largest)}"
    capability = env.config_spec.target_device_capability
    # GB300 measurements favor sort for one row per four-warp program in this
    # crossover range. Multi-row tiles, smaller k, and other targets use topk.
    if (
        k is not None
        and env.backend.uses_triton_compiler
        and not is_hip()
        and capability is not None
        and capability[0] == 10
        and fn.config.num_warps == 4
        and 32 <= k <= 512
    ):
        sorted_keys = fn.new_var("topk_sorted")
        selected_shape = ", ".join(
            [*(f"{sorted_keys}.shape[{dim}]" for dim in range(ndim - 1)), str(k)]
        )
        sort_statements = [
            f"{sorted_keys} = {_selection(keys, 64, None, largest)}",
            f"{selected} = tl.gather({sorted_keys}, tl.broadcast_to(tl.arange(0, {k}){_last_dim_index(ndim)}, [{selected_shape}]), axis={ndim - 1})",
        ]
        # Use physical extents so dynamic shapes specialize this decision again
        # when their padded width or the number of rows per program changes.
        condition = "{tensor}.shape[-1] == 1024 and {tensor}.numel == 1024"
        sort_body = "\n    ".join(sort_statements)
        return f"if {condition}:\n    {sort_body}\nelse:\n    {statement}"
    return statement


def _emit_values_at(
    emit: Callable[[str], None],
    fn: DeviceFunction,
    dtype: torch.dtype,
    prefix: str,
    index: str,
    indices: str,
    k: int | None,
    ndim: int,
    values: str,
) -> None:
    """Assign ``values`` the elements of ``{tensor}`` at ``indices`` along its
    last dim, keeping their bits (signed zeros, NaN payloads) in ``dtype``.

    The elements are cast to ``dtype`` first, as the keys are
    (_emit_canonical_image): a producer such as division may keep an FP16,
    BF16 or float8 value in FP32, and the values must be the rounded ones
    the keys ordered, whatever consumes them.

    TileIR cannot legalize gather: there each output slot reduces the payload
    bits of the lane its index names, one slot at a time, without a K-by-N
    temporary. ``index`` numbers the lanes of the last dim.
    """
    elements = f"{{tensor}}.to({triton_type(dtype)})"
    if CompileEnvironment.current().backend_name != "tileir":
        # Dummy K-padding slots are not stored but still participate in tl.gather.
        emit(
            f"{values} = tl.gather({elements}, tl.minimum({indices}, {{tensor}}.shape[-1] - 1).to(tl.int32), axis={ndim - 1})"
        )
        return
    suffix = _last_dim_index(ndim)
    payloads = fn.new_var(f"{prefix}_payloads")
    ordinal = fn.new_var(f"{prefix}_ordinal")
    slot = fn.new_var(f"{prefix}_slot")
    selected_index = fn.new_var(f"{prefix}_selected_index")
    payload = fn.new_var(f"{prefix}_payload")
    dim = ndim - 1
    # The payloads reduce as unsigned integers of at least 32 bits.
    bits = dtype.itemsize * 8
    width = max(bits, 32)
    count = f"{indices}.shape[-1]" if k is None else str(k)
    emit(f"{payloads} = {elements}.to(tl.uint{bits}, bitcast=True).to(tl.uint{width})")
    emit(f"{ordinal} = tl.arange(0, {indices}.shape[-1]){suffix}")
    emit(f"{values} = tl.full({indices}.shape, 0, tl.uint{width})")
    emit(
        f"for {slot} in range({count}):\n"
        f"    {selected_index} = tl.max(tl.where({ordinal} == {slot}, {indices}, 0), axis={dim})\n"
        f"    {payload} = tl.max(tl.where({index}{suffix} == tl.expand_dims({selected_index}, {dim}), {payloads}, 0), axis={dim})\n"
        f"    {values} = tl.where({ordinal} == {slot}, tl.expand_dims({payload}, {dim}), {values})"
    )
    emit(
        f"{values} = {values}.to(tl.uint{bits}).to({triton_type(dtype)}, bitcast=True)"
    )


def _codegen_rank_selection(
    emit: Callable[[str], None],
    fn: DeviceFunction,
    dtype: torch.dtype,
    k: int | None,
    largest: bool,
    ndim: int,
    prefix: str,
    index: str,
    valid: str,
) -> tuple[str, str]:
    """Sort (k is None) or select 64-bit values, which leave no room for an
    index beside them in a key, and return the variables holding the values
    and the indices.

    The indices come from ranks: an element's index lands at its rank among
    the lanes of ``valid``, the elements ordered before it, equal ones
    (_emit_canonical_image) only from lower indices. Ranks are quadratic in
    the dim, which the selections whose indices go unused skip
    (_emit_image_selection). The values are read at the indices
    (_emit_values_at), keeping the selected elements' bits.
    """
    values = fn.new_var(f"{prefix}_values")
    ranked = fn.new_var(f"{prefix}_ranked")
    _emit_canonical_image(emit, fn, dtype, 64, ranked)
    lead = ":, " * (ndim - 1)
    # Candidates along the second-to-last dim, the elements they count along
    # the last.
    candidate, other = f"[{lead}:, None]", f"[{lead}None, :]"
    cmp = ">" if largest else "<"
    before = (
        f"{valid}{other} & (({ranked}{other} {cmp} {ranked}{candidate}) | "
        f"(({ranked}{other} == {ranked}{candidate}) & ({index}[None, :] < {index}[:, None])))"
    )
    ranks = fn.new_var(f"{prefix}_rank")
    order = fn.new_var(f"{prefix}_order")
    emit(f"{ranks} = tl.sum(tl.where({before}, 1, 0), axis={ndim})")
    # Invert the valid lanes' ranks: position r holds the index ranked r.
    emit(
        f"{order} = tl.sum(tl.where({valid}{candidate} & ({ranks}{candidate} == {index}[None, :]), {index}[:, None], 0), axis={ndim - 1})"
    )
    selected = order
    if k is not None:
        slot = fn.new_var(f"{prefix}_slot")
        selected = fn.new_var(f"{prefix}_selected")
        emit(f"{slot} = tl.arange(0, {k})")
        emit(
            f"{selected} = tl.sum(tl.where({index}[:, None] == {slot}[None, :], {order}{candidate}, 0), axis={ndim - 1})"
        )
    # int64, as the packed path's indices.
    indices = fn.new_var(f"{prefix}_indices")
    emit(f"{indices} = {selected}.to(tl.int64)")
    _emit_values_at(emit, fn, dtype, prefix, index, indices, k, ndim, values)
    return values, indices
