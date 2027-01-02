"""Triton-backend codegen for ops defined in ``helion.language.reduce_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "triton")``
registrations; ``reduce_ops`` imports it at the bottom so registration keeps the
same eager timing as before.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import cast

import torch

from ...language import _decorators
from ...language.reduce_ops import _reduce
from ...language.reduce_ops import histogram
from ..ast_extension import expr_from_string

if TYPE_CHECKING:
    from ..device_function import DeviceFunction
    from ..device_ir import HelperFunctionGraphInfo
    from ..inductor_lowering import CodegenState


EXTREMUM_IS_MAXIMUM: dict[object, bool] = {
    torch.ops.aten.minimum.default: False,
    torch.ops.prims.minimum.default: False,
    torch.ops.aten.maximum.default: True,
    torch.ops.prims.maximum.default: True,
}


def interpreter_hasattr(function: DeviceFunction) -> str:
    """The Python attribute check, even when the generated host shadows it."""
    from .inline_triton_ops import inline_module_names

    names = inline_module_names(function)
    name = function.module_helper_name("hasattr", "_helion_hasattr")
    if name != "hasattr" or "hasattr" in names:
        if name == "hasattr":
            name = function.module_helper_name("_helion_hasattr", "_helion_hasattr_")
        name = function.reserve_module_helper_name(
            name, f"{name}_", interpreter_hasattr, source_names=names
        )
        builtin = function.module_helper_name(
            "_python_hasattr", "_helion_python_hasattr"
        )
        function.codegen.ensure_module_statements(
            f"@triton.constexpr_function\ndef {name}(value, field):\n"
            f"    from builtins import hasattr as {builtin}\n"
            f"    return {builtin}(value, field)",
            generated_helpers=True,
        )
    return name


def match_bfloat16_combine_slots(
    helper: HelperFunctionGraphInfo, parameters: list[ast.AST], returned: ast.AST
) -> None:
    """A Triton bf16 extremum combine must return in each physical slot's dtype.

    Its caller runs it only for kernels without ``fast_math``, whose combine
    functions get the strict extremum
    (``TritonHandlerOpOverrides._bf16_helper_extremum``, which reads the
    same setting): it runs after the lowering, outside the patch that sets
    Inductor's ``use_fast_math`` to the kernel's (``_patched_inductor_config``)."""
    from ..ast_extension import expr_from_string

    def bfloat16_tensor(node: object) -> bool:
        value = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
        return isinstance(value, torch.Tensor) and value.dtype is torch.bfloat16

    if not any(
        node.target in EXTREMUM_IS_MAXIMUM
        and len(node.args) == 2
        and all(bfloat16_tensor(arg) for arg in node.args)
        for node in helper.graph.nodes
    ):
        return
    assert isinstance(returned, ast.Return) and returned.value is not None
    inputs = helper.find_input_nodes()
    logical = helper.graph.output_node().args[0]
    slots = logical if isinstance(logical, (tuple, list)) else (logical,)
    values = (
        returned.value.elts
        if isinstance(returned.value, ast.Tuple)
        else [returned.value]
    )
    if len(inputs) != 2 * len(values) or len(slots) != len(values):
        return
    for i, value in enumerate(values):
        if bfloat16_tensor(inputs[i]) and bfloat16_tensor(slots[i]):
            # A logical bf16 quotient may physically be fp32. The declared
            # operands of an intermediate min/max do not determine this type.
            values[i] = cast(
                "ast.expr",
                expr_from_string(
                    "tl.cast({value}, {parameter}.dtype)",
                    value=value,
                    parameter=parameters[i],
                ),
            )
    if not isinstance(returned.value, ast.Tuple):
        returned.value = values[0]


@_decorators.codegen(_reduce, "triton")
def _(state: CodegenState) -> ast.AST | list[ast.AST]:
    """Generate code for reduce with combine function."""

    combine_graph_id = state.proxy_arg(0)
    dim = state.proxy_arg(2)
    keep_dims = state.proxy_arg(3)
    is_tuple_input = state.proxy_arg(4)
    reduced_dim = dim
    if dim is not None:
        shape = [*state.proxy_tensor_arg(1).size()]
        dim = state.tile_strategy.physical_dim(shape, cast("int", dim))
        if dim < 0:
            # Triton's interpreter needs the positive physical axis.
            dim += len(state.tile_strategy.physical_dims(shape))

    # The inputs come masked on their tiles' masks; the lanes of a padded
    # hl.arange take their masked value below (_mask_padded_range_lanes).
    if is_tuple_input:
        # For tuple inputs, we need to handle the tuple structure
        input_tensor = state.ast_args[1]
        if isinstance(input_tensor, tuple):
            from ..ast_extension import create

            input_tensor = create(ast.Tuple, elts=list(input_tensor), ctx=ast.Load())
        else:
            input_tensor = state.ast_arg(1)
    else:
        input_tensor = state.ast_arg(1)
    input_tensor = _mask_padded_range_lanes(state, input_tensor, reduced_dim)
    from .scan_ops import _register_interpreted_arithmetic

    helper_func_name = _register_helper_function(state, cast("int", combine_graph_id))
    helper_func_name = _register_interpreted_arithmetic(
        state, cast("int", combine_graph_id), helper_func_name
    )
    reduce_expr = _create_reduce_expression(
        input_tensor, dim, helper_func_name, bool(keep_dims)
    )

    if is_tuple_input:
        # One bound reduction serves every result.
        inputs = state.proxy_arg(1)
        assert isinstance(inputs, (tuple, list))
        return state.tuple_results(reduce_expr, len(inputs), prefix="reduce_tuple")
    return reduce_expr


def _mask_padded_range_lanes(
    state: CodegenState, value: ast.AST, dim: object
) -> ast.AST:
    """``value``, the reduction's input (a tuple of inputs), with the lanes
    past the length of a padded ``hl.arange`` on the reduced dims set to each
    input's ``other``.

    The inputs come masked on their tiles' masks (``_mask_to``), but
    ``hl.load(x, [i, hl.arange(200)])`` has 256 lanes, which no tile's mask
    covers: ``hl.reduce(fn, row + 1.0, dim=0)`` reduced the 56 past the range
    too.  An input left without its ``_mask_to`` holds ``other`` in those
    lanes already (``remove_unnecessary_masking``)."""
    nodes = state.fx_node.args[1] if state.fx_node is not None else None
    if isinstance(value, ast.Tuple):
        assert isinstance(nodes, (list, tuple))
        value.elts = [
            cast("ast.expr", _mask_input(state, elt, node, dim))
            for elt, node in zip(value.elts, nodes, strict=True)
        ]
        return value
    return _mask_input(state, value, nodes, dim)


def _mask_input(
    state: CodegenState, value: ast.AST, node: object, dim: object
) -> ast.AST:
    """One input of ``_mask_padded_range_lanes``.  As in
    ``ReductionLowering._mask_padded_range_lanes``, a reduced dim of the
    range's own length (a tile kernel's reduction dim) is left alone: the
    ``_mask_to`` masks its lanes already.  hl.reduce is never rolled, so its
    reduction is persistent."""
    from ...language._tracing_ops import _mask_to
    from ..compile_environment import CompileEnvironment
    from ..indexing_strategy import codegen_padding
    from .tracing_ops import _typed_mask_select

    if not isinstance(node, torch.fx.Node) or node.target is not _mask_to:
        return value
    source, other = node.args
    fake = node.meta["val"]
    assert isinstance(other, (int, float, bool))
    assert isinstance(source, torch.fx.Node)
    if not isinstance(fake, torch.Tensor):
        return value
    env = CompileEnvironment.current()
    sizes = [*fake.size()]
    # The mask indexes the value's physical dims: a flattened tile's dims
    # share one.
    physical_dims = state.tile_strategy.physical_dims(sizes)
    found = (
        codegen_padding(source, state.device_function, physical_dims=physical_dims)
        or ()
    )
    offset = fake.ndim - len(found)
    for reduced in range(fake.ndim) if dim is None else [cast("int", dim) % fake.ndim]:
        length = found[reduced - offset] if reduced >= offset else None
        block_id = env.resolve_block_id(sizes[reduced])
        (physical,) = [
            index for index, dims in enumerate(physical_dims) if reduced in dims
        ]
        if length is None:
            extent = sizes[reduced]
            if (
                block_id is not None
                or not isinstance(extent, int)
                or extent <= 0
                or extent.bit_count() == 1
                or physical_dims[physical] != [reduced]
            ):
                continue
            # A materialized literal dimension has no tile mask. Its physical
            # width is the next power of two; the caller's identity belongs in
            # those inactive lanes at the dtype of the actual operand.
            length = extent
        elif isinstance(length, str):
            selection = env.backend.where_expr(length, "{value}", "{other}")
            value = _typed_mask_select(state, selection, value, other, fake.dtype)
            continue
        elif block_id is not None and env.block_sizes[block_id].size == length:
            continue
        selection = env.backend.mask_padded_range_lanes(
            "{value}", length, physical, len(physical_dims), "{other}"
        )
        if selection is not None:
            value = _typed_mask_select(state, selection, value, other, fake.dtype)
    return value


def _register_helper_function(state: CodegenState, combine_graph_id: int) -> str:
    """Register the helper function and return its final name."""
    from ..device_ir import HelperFunctionGraphInfo

    helper_graph_info = state.get_graph(combine_graph_id)
    assert isinstance(helper_graph_info, HelperFunctionGraphInfo)
    from .inline_triton_ops import inline_module_names

    state.codegen.device_function.register_helper_function(
        helper_graph_info, inline_module_names(state.device_function)
    )
    # Get the final name from the helper manager (which uses the namespace)
    return state.codegen.device_function.helper_manager.get_final_name(
        helper_graph_info
    )


def _create_reduce_expression(
    input_tensor: ast.AST, dim: object, helper_func_name: str, keep_dims: bool
) -> ast.AST:
    """Create the tl.reduce expression."""
    from ..ast_extension import expr_from_string

    if dim is None:
        # Reduce all dimensions
        if keep_dims:
            template = "tl.reduce({input_tensor}, None, {combine}, keep_dims=True)"
        else:
            template = "tl.reduce({input_tensor}, None, {combine})"
        return expr_from_string(
            template,
            combine=ast.Name(id=helper_func_name, ctx=ast.Load()),
            input_tensor=input_tensor,
        )
    # Reduce specific dimension
    if keep_dims:
        template = "tl.reduce({input_tensor}, {dim_value}, {combine}, keep_dims=True)"
    else:
        template = "tl.reduce({input_tensor}, {dim_value}, {combine})"
    return expr_from_string(
        template,
        combine=ast.Name(id=helper_func_name, ctx=ast.Load()),
        input_tensor=input_tensor,
        # pyrefly: ignore [bad-argument-type]
        dim_value=ast.Constant(value=dim),
    )


@_decorators.codegen(histogram, "triton")
def _(state: CodegenState) -> ast.AST:
    """``tl.histogram`` (on Gluon, ``gl.histogram``: ``gluon_layout`` gives its
    result a layout), counting the given mask's elements that a lane of the
    values holds: not the lanes past the end of a tile or of a padded literal
    extent."""
    from .scan_ops import _scanned_lanes_valid

    num_bins = state.proxy_arg(1)
    masks = ["{mask}"] if state.proxy_arg(2) is not None else []
    if (valid := _scanned_lanes_valid(state, state.proxy_tensor_arg(0), 0)) is not None:
        masks.append(valid)
    mask = " & ".join(f"({m})" for m in masks) if masks else "None"
    return expr_from_string(
        f"tl.histogram({{value}}, {num_bins}, mask={mask})",
        value=state.ast_arg(0),
        **({"mask": state.ast_arg(2)} if state.proxy_arg(2) is not None else {}),
    )
