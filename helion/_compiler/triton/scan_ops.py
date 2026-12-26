"""Triton-backend codegen for ops defined in ``helion.language.scan_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "triton")``
registrations; ``scan_ops`` imports it at the bottom so registration keeps the
same eager timing as before.
"""

from __future__ import annotations

import ast
import inspect
import operator
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch._prims_common import is_integer_dtype

from ...language import _decorators
from ...language.scan_ops import _associative_scan
from ..ast_extension import create
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from .reduce_ops import _register_helper_function
from .reduce_ops import interpreter_hasattr
from .tracing_ops import _tile_mask_expr
from .tracing_ops import _typed_mask_literal

if TYPE_CHECKING:
    from ..device_ir import DeviceIR
    from ..inductor_lowering import CodegenState


def simplify_combine_views(device_ir: DeviceIR) -> None:
    """Triton passes scalar slots to a scan or reduction callback.

    Each argument has one element. Views, constant fills and deterministic
    pointwise operations preserve uniformity, even when a value is expanded
    and a lane selected later. Keep just one element per intermediate so
    lowering emits no broadcast indexing on Triton's scalars.
    """
    from ..device_ir import HelperFunctionGraphInfo

    for info in device_ir.graphs:
        if isinstance(info, HelperFunctionGraphInfo):
            _simplify_uniform_views(info.graph)


_ATEN = torch.ops.aten
_UNIFORM_VIEWS = frozenset(
    {
        _ATEN.unsqueeze.default,
        _ATEN.squeeze.default,
        _ATEN.squeeze.dim,
        _ATEN.squeeze.dims,
        _ATEN.view.default,
        _ATEN.reshape.default,
        _ATEN._unsafe_view.default,
        _ATEN.permute.default,
        _ATEN.transpose.int,
        _ATEN.t.default,
        _ATEN.expand.default,
        _ATEN.repeat.default,
        _ATEN.select.int,
        _ATEN.slice.Tensor,
        _ATEN.alias.default,
        _ATEN.detach.default,
    }
)


def _simplify_uniform_views(graph: torch.fx.Graph) -> None:
    if not any(
        n.target in _UNIFORM_VIEWS or n.target is _ATEN.where.self for n in graph.nodes
    ):
        return
    for node in graph.nodes:
        if node.op == "output":
            continue
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor) or any(
            type(d) is not int or d <= 0 for d in value.shape
        ):
            return
        if value.numel() != 1 and (
            node.op == "placeholder" or any(user.op == "output" for user in node.users)
        ):
            return
        if node.op == "placeholder":
            # For a multidimensional scan, [1] stands in for a whole
            # slice. A squeeze need not remove the axis at runtime, and
            # treating it as a scalar can change downstream promotion.
            if value.ndim:
                return
            continue
        op = node.target
        if op is torch.ops.prims.iota.default:
            if value.numel() != 1:
                return
            continue
        if (
            not isinstance(op, torch._ops.OpOverload)
            or op._schema.is_mutable
            or torch.Tag.nondeterministic_seeded in op.tags
            or (
                op not in _UNIFORM_VIEWS
                and torch.Tag.pointwise not in op.tags
                and op
                not in (
                    torch.ops.prims.convert_element_type.default,
                    _ATEN.full.default,
                    _ATEN.scalar_tensor.default,
                )
            )
        ):
            return
    for node in list(graph.nodes):
        if node.target in _UNIFORM_VIEWS:
            source = node.args[0]
            assert isinstance(source, torch.fx.Node)
            # Preserve the distinction between scalar and dimensioned
            # operands for dtype promotion, even though both are passed
            # as scalars by Triton. Do not emit a reshape for that edge.
            if bool(node.meta["val"].ndim) == bool(source.meta["val"].ndim):
                node.replace_all_uses_with(source)
                graph.erase_node(node)
                continue
            node.meta["singleton_combine_view"] = True
        elif node.target is torch.ops.prims.iota.default:
            from ..inductor_lowering_extra import _wrapped_integer

            start = node.kwargs["start"]
            dtype = node.meta["val"].dtype
            # arange wraps an out-of-range start in its integer dtype.
            # Some interpreter constant builders require it in range.
            if isinstance(start, int) and is_integer_dtype(dtype):
                start = _wrapped_integer(start, dtype)
            node.target = _ATEN.full.default
            node.args = ([], start)
            node.kwargs = {k: node.kwargs[k] for k in ("dtype", "device")}
        elif node.target is _ATEN.full.default:
            # Generate a scalar constant while retaining the logical
            # rank for consumers' dtype promotion.
            node.update_arg(0, [])
        elif node.target is _ATEN.where.self:
            _promote_combine_where(graph, node)
        if node.op == "call_function" and node.meta["val"].shape not in ((), (1,)):
            node.meta["val"] = node.meta["val"].new_empty((1,))
            node.meta.pop("tensor_meta", None)


def _promote_combine_where(graph: torch.fx.Graph, node: torch.fx.Node) -> None:
    # tl.where sees two scalar slots, so it cannot reconstruct PyTorch's
    # promotion of a dimensioned operand with a zero-dimensional one.
    dtype = node.meta["val"].dtype
    for i in (1, 2):
        arm = node.args[i]
        if not isinstance(arm, torch.fx.Node) or arm.meta["val"].dtype == dtype:
            continue
        with graph.inserting_before(node):
            promoted = graph.call_function(
                torch.ops.prims.convert_element_type.default, (arm, dtype)
            )
        promoted.meta["val"] = arm.meta["val"].to(dtype)
        promoted.meta["location"] = node.meta["location"]
        node.update_arg(i, promoted)


@_decorators.codegen(_associative_scan, "triton")
def _(state: CodegenState) -> ast.AST | list[ast.AST]:
    """Generate code for associative scan with combine function."""

    combine_graph_id = state.proxy_arg(0)
    dim = state.proxy_arg(2)
    reverse = state.proxy_arg(3)
    is_tuple_input = state.proxy_arg(4)

    input_tensor = _get_input_tensor_ast(state, bool(is_tuple_input))
    helper_func_name = _register_helper_function(state, cast("int", combine_graph_id))
    valid, suffix = _scan_valid_lanes(state, cast("int", dim), bool(reverse))
    combine = (
        None if is_tuple_input else _plain_combine(state, cast("int", combine_graph_id))
    )
    helper_func_name = _register_interpreted_arithmetic(
        state, cast("int", combine_graph_id), helper_func_name
    )
    if (
        valid is not None
        and (identity := _combine_identity(state, combine, cast("int", dim)))
        is not None
    ):
        # An add or a multiply skips a lane that holds its identity.
        input_tensor = _identity_outside(state, input_tensor, valid, identity)
        valid = None
    if valid is not None:
        # A flag beside each value keeps the lanes that hold no element out
        # of the combine.
        input_tensor, helper_func_name = _with_validity(
            state, input_tensor, valid, helper_func_name, bool(is_tuple_input)
        )
    if suffix is not None:
        # Keep the preceding registered or jagged semantics in the padded
        # positions. Only the literal scanned extent adds a new constraint.
        input_tensor, helper_func_name = _with_validity(
            state,
            input_tensor,
            suffix,
            helper_func_name,
            bool(is_tuple_input) or valid is not None,
            preserve_suffix=True,
        )
    scan_expr = _create_scan_expression(
        input_tensor,
        state.tile_strategy.physical_dim(
            [*state.proxy_tensor_arg(1).size()], cast("int", dim)
        ),
        helper_func_name,
        bool(reverse),
    )

    if is_tuple_input:
        # One bound scan serves every result.
        inputs = state.proxy_arg(1)
        assert isinstance(inputs, (tuple, list))
        return state.tuple_results(scan_expr, len(inputs), prefix="scan_tuple")
    if valid is not None or suffix is not None:
        return expr_from_string("{scan}[0]", scan=scan_expr)
    return scan_expr


def _literal_scan_mask(
    state: CodegenState, tensor: torch.Tensor, dim: int
) -> str | None:
    size = tensor.size(dim)
    # Materialized literal axes such as a three-input stack have no tile
    # mask. Only its own physical axis can be compared to the literal.
    if not isinstance(size, int) or size <= 0 or size.bit_count() == 1:
        return None
    shape = list(tensor.size())
    physical = state.tile_strategy.physical_dim(shape, dim)
    if state.tile_strategy.physical_dims(shape)[physical] != [dim]:
        return None
    expand = state.tile_strategy.expand_str(shape, dim)
    return f"tl.broadcast_to((tl.arange(0, {{value}}.shape[{physical}]) < {size}){expand}, {{value}}.shape)"


def _scanned_lanes_valid(
    state: CodegenState, tensor: torch.Tensor, dim: int
) -> str | None:
    """The existing tile or reduction predicate for one scanned dimension."""
    env = CompileEnvironment.current()
    block = env.resolve_block_id(tensor.size(dim))
    if block is None:
        return _literal_scan_mask(state, tensor, dim)
    return _tile_mask_expr(
        state.device_function,
        tensor.size(),
        (env.canonical_block_id(block),),
        operand="{value}",
    )


def _with_validity(
    state: CodegenState,
    input_tensor: ast.AST,
    valid: str,
    helper_func_name: str,
    is_tuple: bool,
    *,
    preserve_suffix: bool = False,
) -> tuple[ast.AST, str]:
    """Add a validity flag and pass a lone valid side through the combine.

    With ``preserve_suffix``, two wholly inactive suffixes keep the result of
    the original combine so their exposed physical words remain intact.
    """
    if is_tuple:
        assert isinstance(input_tensor, (ast.Tuple, ast.List))
        values = list(input_tensor.elts)
    else:
        values = [input_tensor]
    count = len(values)
    left = [f"a{i}" for i in range(count)]
    right = [f"b{i}" for i in range(count)]
    combined = [f"c{i}" for i in range(count)]
    # A tuple scan's traced combine returns a tuple, of one value too.
    results = f"({', '.join(combined)},)" if is_tuple else combined[0]
    both = "    both = a_valid & b_valid\n"
    select = "tl.where(both, {c}, tl.where(a_valid, {a}, {b}))"
    if preserve_suffix:
        # In a reverse scan the inactive suffix contains only original
        # padded lanes. Fold two of those lanes with the original operator
        # so any consumer that sees a physical lane gets its original word.
        both = ""
        select = (
            "tl.where(a_valid, tl.where(b_valid, {c}, {a}), "
            "tl.where(b_valid, {b}, {c}))"
        )
    elif CompileEnvironment.current().backend_name == "tileir":
        # TileIR derives one identity from the operations consuming each
        # pair. AND and OR disagree for the validity flags. Nested selects
        # leave only the OR that publishes whether either lane is valid.
        both = ""
        select = "tl.where(a_valid, tl.where(b_valid, {c}, {a}), {b})"
    selected = ", ".join(
        select.format(c=c, a=a, b=b)
        for a, b, c in zip(left, right, combined, strict=True)
    )
    name = _scan_module_name(state, f"{helper_func_name}_valid_lanes", key=object())
    state.codegen.module_statements.append(
        state.device_function.mark_generated_module_statement(
            statement_from_string(
                "@triton.jit\n"
                f"def {name}({', '.join([*left, 'a_valid', *right, 'b_valid'])}):\n"
                f"    {results} = {helper_func_name}({', '.join([*left, *right])})\n"
                f"{both}"
                f"    return {selected}, a_valid | b_valid\n"
            )
        )
    )
    operands = create(
        ast.Tuple,
        elts=[*values, expr_from_string(valid, value=values[0])],
        ctx=ast.Load(),
    )
    return operands, name


def _scan_valid_lanes(
    state: CodegenState, dim: int, reverse: bool
) -> tuple[str | None, str | None]:
    """The lanes along ``dim`` that hold elements, where a scan in that
    direction could fold the others in, or None.

    A reverse scan folds the lanes after each element, which run past the end
    of the dim's block (``_scanned_lanes_valid``).  A jagged tile whose rows
    run along ``dim`` (its mask spans the dim) leaves lanes without elements
    between the others, so a scan in either direction skips the lanes outside
    that tile's mask too.
    """
    value = state.proxy_arg(1)
    tensor = value[0] if isinstance(value, (tuple, list)) else value
    assert isinstance(tensor, torch.Tensor)
    # ``dim=-1`` names the last dim, which the jagged dims below must skip.
    dim %= tensor.ndim
    env = CompileEnvironment.current()
    masks = [
        _scanned_lanes_valid(state, tensor, other)
        for other, size in enumerate(tensor.size())
        if other != dim
        and (block := env.resolve_block_id(size)) is not None
        and env.is_jagged_tile(block)
        and any(
            env.known_equal(mask_size, tensor.size(dim))
            for mask_size in env.jagged_tile_mask_shapes[block]
        )
    ]
    suffix = None
    if reverse:
        registered_scan = (
            _scanned_lanes_valid(state, tensor, dim)
            if env.resolve_block_id(tensor.size(dim)) is not None
            else None
        )
        masks.append(registered_scan)
        # One operand can have just the padded physical width, while another
        # still identifies the literal scan extent. A tuple has one shared
        # validity flag, so only a unique proven predicate can be applied.
        operands = value if isinstance(value, (tuple, list)) else (tensor,)
        physical_axes = state.tile_strategy.physical_dims(list(tensor.shape))
        compatible = [
            operand
            for operand in operands
            if isinstance(operand, torch.Tensor)
            and operand.ndim == tensor.ndim
            and state.tile_strategy.physical_dims(list(operand.shape)) == physical_axes
        ]
        literals = {
            predicate
            for operand in compatible
            if (predicate := _literal_scan_mask(state, operand, dim)) is not None
        }
        if len(literals) == 1:
            candidate = literals.pop()
            if (
                registered_scan is None
                or _literal_scan_mask(state, tensor, dim) != candidate
            ):
                suffix = candidate
    present = [mask for mask in masks if mask is not None]
    registered = " & ".join(f"({mask})" for mask in present) if present else None
    return registered, suffix


def _identity_outside(
    state: CodegenState, input_tensor: ast.AST, valid: str, identity: float
) -> ast.AST:
    """``input_tensor`` with ``identity`` in the lanes outside ``valid``."""
    tensor = state.proxy_arg(1)
    assert isinstance(tensor, torch.Tensor)
    other = _typed_mask_literal(identity, tensor.dtype)
    return expr_from_string(
        f"tl.where({valid}, {{value}}, {other})",
        value=input_tensor,
    )


def _interpreted_bfloat16_combine_word(left: int, right: int, multiply: bool) -> int:
    """Add or multiply two interpreted words exactly, then round once to bf16."""
    left_magnitude, right_magnitude = left & 0x7FFF, right & 0x7FFF
    if left_magnitude >= 0x7F80 or right_magnitude >= 0x7F80:
        if left_magnitude > 0x7F80 or right_magnitude > 0x7F80:
            return 0x7FC0
        if multiply:
            if left_magnitude == 0 or right_magnitude == 0:
                return 0x7FC0  # zero times infinity
            return 0x7F80 | ((left ^ right) & 0x8000)
        if left_magnitude == right_magnitude and left != right:
            return 0x7FC0  # opposite infinities
        return left if left_magnitude == 0x7F80 else right

    def units(word: int) -> int:
        exponent = (word >> 7) & 0xFF
        significand = (word & 0x7F) + (128 if exponent else 0)
        magnitude = significand << (exponent - 1) if exponent else significand
        return -magnitude if word & 0x8000 else magnitude

    if multiply:
        # Each input is in units of 2**-133, so the product has 133 more
        # fractional bits than a bf16 subnormal. Round only once below.
        total = units(left) * units(right)
        min_shift = 133
        zero_sign = (left ^ right) & 0x8000
    else:
        total = units(left) + units(right)
        min_shift = 0
        zero_sign = left & right & 0x8000  # only -0 + -0 is negative zero
    if total == 0:
        return zero_sign
    magnitude = -total if total < 0 else total
    shift = magnitude.bit_length() - 8
    if shift < min_shift:
        shift = min_shift
    quantum = 1 << shift
    rounded = magnitude >> shift
    remainder = magnitude & (quantum - 1)
    if 2 * remainder > quantum or 2 * remainder == quantum and rounded & 1:
        rounded += 1
    # A carry from rounding increments the encoded exponent directly.
    encoded = ((shift - min_shift) << 7) + rounded
    if encoded > 0x7F80:
        encoded = 0x7F80
    return encoded | (0x8000 if total < 0 else 0)


def _scan_module_name(
    state: CodegenState,
    preferred: str,
    *,
    key: object = _interpreted_bfloat16_combine_word,
) -> str:
    """Reserve a module helper against both host and inline device names."""
    from .inline_triton_ops import inline_module_names

    return state.device_function.reserve_module_helper_name(
        preferred,
        f"_helion_{preferred}",
        key,
        source_names=inline_module_names(state.device_function),
    )


def _bfloat16_scan_operator(
    state: CodegenState, op: type[ast.Add | ast.Mult | ast.Sub]
) -> str:
    # A custom combine may mix integer slots, physical fp32 registers and
    # encoded bf16. Inspect both operands before choosing the interpreter path.
    word = _scan_module_name(state, "interpreted_bf16_combine_word")
    source = inspect.getsource(_interpreted_bfloat16_combine_word).replace(
        "def _interpreted_bfloat16_combine_word(", f"def {word}(", 1
    )
    state.codegen.ensure_module_statements(
        "@triton.constexpr_function\n" + source, generated_helpers=True
    )
    vector = _scan_module_name(state, "interpreted_bf16_array")
    state.codegen.ensure_module_statements(
        f"@triton.constexpr_function\ndef {vector}(output, left, right, multiply):\n"
        "    import numpy as np\n"
        "    for a, b, dest in np.nditer((left, right, output),"
        " op_flags=(('readonly',), ('readonly',), ('writeonly',))):\n"
        f"        dest[...] = {word}(a.item(), b.item(), multiply)\n",
        generated_helpers=True,
    )
    multiply = op is ast.Mult
    base, symbol = {
        ast.Add: ("interpreted_bf16_add", "+"),
        ast.Mult: ("interpreted_bf16_mul", "*"),
        ast.Sub: ("interpreted_bf16_sub", "-"),
    }[op]
    name = _scan_module_name(state, base)
    check = interpreter_hasattr(state.device_function)
    # A - B is A + (-B), including for signed zeros and infinities.
    negate = (
        "        right = (right.to(tl.uint16, bitcast=True) ^ 0x8000).to(tl.uint16).to(tl.bfloat16, bitcast=True)\n"
        if op is ast.Sub
        else ""
    )
    state.codegen.ensure_module_statements(
        f"@triton.jit\ndef {name}(left, right):\n"
        f"    if tl.constexpr({check}(left, 'handle') and {check}(left.handle, 'data')"
        f" and {check}(right, 'handle') and {check}(right.handle, 'data')"
        " and left.dtype == tl.bfloat16 and right.dtype == tl.bfloat16):\n"
        f"{negate}"
        "        if tl.constexpr(not left.type.is_block() and not right.type.is_block()):\n"
        f"            result = {word}(left.handle.data.item(), right.handle.data.item(), {multiply})\n"
        "            return tl.full([], result, tl.uint16).to(tl.bfloat16, bitcast=True)\n"
        "        else:\n"
        "            l, r = tl.broadcast(left, right)\n"
        "            words = tl.full(l.shape, 0, tl.uint16)\n"
        f"            {vector}(words.handle.data, l.handle.data, r.handle.data, {multiply})\n"
        "            return words.to(tl.bfloat16, bitcast=True)\n"
        "    else:\n"
        f"        return left {symbol} right",
        generated_helpers=True,
    )
    return name


def _bfloat16_unary(state: CodegenState, *, negate: bool) -> str:
    """Negate bf16 words or round a numeric value to bf16 in the interpreter."""
    base = "interpreted_bf16_neg" if negate else "interpreted_bf16_round"
    name = _scan_module_name(state, base)
    check = interpreter_hasattr(state.device_function)
    if negate:
        condition = "value.dtype == tl.bfloat16"
        body = "        word = value.to(tl.uint16, bitcast=True) ^ 0x8000\n"
        native = "-value"
    else:
        condition = "value.dtype != tl.bfloat16"
        # A direct integer cast in the interpreter constructs the storage
        # word instead of converting the number. Convert to fp32 first.
        # The discarded low half rounds the bf16 significand to nearest
        # even. Handle NaN separately so a payload cannot round to infinity.
        body = (
            "        single = value.to(tl.float32)\n"
            "        bits = single.to(tl.uint32, bitcast=True)\n"
            # Only an fp32 value exactly at a bf16 midpoint can round
            # twice. Move one bit toward the original magnitude there.
            "        if tl.constexpr(value.dtype == tl.float64 or value.dtype == tl.int32 or value.dtype == tl.uint32 or value.dtype == tl.int64 or value.dtype == tl.uint64):\n"
            "            tie = (bits & 65535) == 32768\n"
            # The midpoint itself fits back into the input type. A rounded
            # integer endpoint (e.g. 2**63) might not, so clear non-ties.
            "            exact = tl.where(tie, single, 0.0).to(value.dtype)\n"
            "            down = tl.where(value < 0, value > exact, value < exact)\n"
            "            up = tl.where(value < 0, value < exact, value > exact)\n"
            "            bits = bits - (tie & down).to(tl.uint32) + (tie & up).to(tl.uint32)\n"
            "        high = bits >> 16\n"
            "        rounded = high + (((bits & 65535) + 32767 + (high & 1)) >> 16)\n"
            "        word = tl.where((bits & 0x7fffffff) > 0x7f800000, 0x7fc0, rounded)\n"
        )
        native = "tl.cast(value, tl.bfloat16)"
    state.codegen.ensure_module_statements(
        f"@triton.jit\ndef {name}(value):\n"
        f"    if tl.constexpr({check}(value, 'handle') and {check}(value.handle, 'data')"
        f" and {condition}):\n"
        f"{body}"
        "        return word.to(tl.uint16).to(tl.bfloat16, bitcast=True)\n"
        "    else:\n"
        f"        return {native}",
        generated_helpers=True,
    )
    return name


def _bfloat16_widen(state: CodegenState) -> str:
    """The interpreter's numerical conversion loses bf16 subnormals."""
    name = _scan_module_name(state, "interpreted_bf16_widen")
    check = interpreter_hasattr(state.device_function)
    state.codegen.ensure_module_statements(
        f"@triton.jit\ndef {name}(value):\n"
        f"    if tl.constexpr({check}(value, 'handle') and {check}(value.handle, 'data')"
        " and value.dtype == tl.bfloat16):\n"
        "        word = value.to(tl.uint16, bitcast=True)\n"
        "        return (word.to(tl.uint32) << 16).to(tl.float32, bitcast=True)\n"
        "    else:\n"
        "        return tl.cast(value, tl.float32)",
        generated_helpers=True,
    )
    return name


def _register_interpreted_arithmetic(
    state: CodegenState, graph_id: int, name: str
) -> str:
    if CompileEnvironment.current().backend_name != "triton":
        return name
    manager = state.device_function.helper_manager
    if variant := manager.scan_word_operators.get(name):
        return variant[0]
    helper = state.get_graph(graph_id)
    operations: dict[type[ast.AST] | str, str] = {}
    for node in helper.graph.nodes:
        value = node.meta.get("val")
        if (
            node.op != "call_function"
            or not isinstance(value, torch.Tensor)
            or value.dtype is not torch.bfloat16
        ):
            continue
        if node.target in (
            operator.neg,
            torch.neg,
            torch.ops.aten.neg.default,
            torch.ops.prims.neg.default,
        ):
            if ast.USub not in operations:
                operations[ast.USub] = _bfloat16_unary(state, negate=True)
            continue
        if node.target in (
            torch.ops.prims.convert_element_type.default,
            torch.ops.aten._to_copy.default,
        ):
            if "tl.bfloat16" not in operations:
                operations["tl.bfloat16"] = _bfloat16_unary(state, negate=False)
            continue
        if node.target in (
            operator.sub,
            torch.sub,
            torch.ops.aten.sub.Tensor,
            torch.ops.prims.sub.default,
        ):
            op = ast.Sub
        elif node.target in (
            operator.add,
            torch.add,
            torch.ops.aten.add.Tensor,
            torch.ops.prims.add.default,
        ):
            op = ast.Add
        elif node.target in (
            operator.mul,
            torch.mul,
            torch.ops.aten.mul.Tensor,
            torch.ops.prims.mul.default,
        ):
            op = ast.Mult
        else:
            continue
        if op not in operations:
            operations[op] = _bfloat16_scan_operator(state, op)
    if any(
        isinstance(node.meta.get("val"), torch.Tensor)
        and node.meta["val"].dtype == torch.bfloat16
        for node in helper.graph.nodes
    ) and any(
        isinstance(node.meta.get("val"), torch.Tensor)
        and node.meta["val"].dtype == torch.float32
        for node in helper.graph.nodes
    ):
        operations["tl.float32"] = _bfloat16_widen(state)
        # Promotion can also introduce a cast which has no FX node.
        if "tl.bfloat16" not in operations:
            operations["tl.bfloat16"] = _bfloat16_unary(state, negate=False)
    if not operations:
        return name
    scan_name = _scan_module_name(state, f"{name}_bf16_scan")
    manager.scan_word_operators[name] = (scan_name, operations)
    return scan_name


class InterpretedScanArithmetic(ast.NodeTransformer):
    """Use numerical words for physical bf16 ops inside the scan callback."""

    def __init__(self, operations: dict[type[ast.AST] | str, str]) -> None:
        self.operations = operations

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.USub) and (name := self.operations.get(ast.USub)):
            return expr_from_string(
                "{op}({value})",
                op=ast.Name(id=name, ctx=ast.Load()),
                value=node.operand,
            )
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if (
            len(node.args) == 2
            and not node.keywords
            and ast.unparse(node.func) == "tl.cast"
        ):
            dtype = ast.unparse(node.args[1])
            if name := self.operations.get(dtype):
                return expr_from_string(
                    "{op}({value})",
                    op=ast.Name(id=name, ctx=ast.Load()),
                    value=node.args[0],
                )
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        for op, name in self.operations.items():
            if isinstance(op, type) and isinstance(node.op, op):
                return expr_from_string(
                    "{op}({left}, {right})",
                    op=ast.Name(id=name, ctx=ast.Load()),
                    left=node.left,
                    right=node.right,
                )
        return node


def _plain_combine(state: CodegenState, combine_graph_id: int) -> str | None:
    """Identify a scan helper consisting solely of an addition or multiplication."""
    from ..device_ir import HelperFunctionGraphInfo

    helper = state.get_graph(combine_graph_id)
    assert isinstance(helper, HelperFunctionGraphInfo)
    calls = [node for node in helper.graph.nodes if node.op == "call_function"]
    operands = helper.graph.find_nodes(op="placeholder")
    if len(calls) != 1 or len(operands) != 2:
        return None
    (call,) = calls
    if (
        call.kwargs
        or sorted(map(id, call.args)) != sorted(map(id, operands))
        or helper.graph.output_node().args[0] is not call
    ):
        # Another form, or a traced but unused add (``a + b; return b``).
        return None
    if call.target in (operator.add, torch.add, torch.ops.aten.add.Tensor):
        return "add"
    if call.target in (operator.mul, torch.mul, torch.ops.aten.mul.Tensor):
        return "mul"
    return None


def _combine_identity(
    state: CodegenState, combine: str | None, dim: int
) -> int | float | None:
    if combine == "add":
        tensor = state.proxy_tensor_arg(1)
        if tensor.dtype.is_floating_point:
            env = CompileEnvironment.current()
            axis = dim % tensor.ndim
            if env.resolve_block_id(tensor.size(axis)) is None or any(
                other != axis
                and isinstance(size, int)
                and size > 0
                and size.bit_count() != 1
                and env.resolve_block_id(size) is None
                for other, size in enumerate(tensor.size())
            ):
                # The literal is scanned, or its physical width receives a
                # different tile's mask. Pass a live negative zero through.
                return None
            if tensor.dtype in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.float64,
            ):
                # For IEEE addition, -0 is neutral for both signs of zero.
                return -0.0
        return 0
    return 1 if combine == "mul" else None


def _get_input_tensor_ast(state: CodegenState, is_tuple_input: bool) -> ast.AST:
    """Get the input tensor AST, handling tuple inputs specially."""
    if not is_tuple_input:
        return state.ast_arg(1)

    raw_input = state.ast_args[1]
    if isinstance(raw_input, tuple):
        tuple_elts = [
            elt if isinstance(elt, ast.AST) else ast.Constant(value=elt)
            for elt in raw_input
        ]
        return create(ast.Tuple, elts=tuple_elts, ctx=ast.Load())
    return state.ast_arg(1)


def _create_scan_expression(
    input_tensor: ast.AST, dim: int, helper_func_name: str, reverse: bool
) -> ast.AST:
    """Create the tl.associative_scan expression."""
    template = (
        "tl.associative_scan({input_tensor}, {dim_value}, {combine}, reverse=True)"
        if reverse
        else "tl.associative_scan({input_tensor}, {dim_value}, {combine})"
    )
    return expr_from_string(
        template,
        combine=ast.Name(id=helper_func_name, ctx=ast.Load()),
        input_tensor=input_tensor,
        dim_value=ast.Constant(value=dim),
    )
