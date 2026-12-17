"""Triton-backend codegen for the ops defined in ``helion.language.inline_triton_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "triton")``
registrations; ``inline_triton_ops`` imports it at the bottom so registration
keeps the same eager timing as before.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from collections.abc import Sequence
import inspect
import re
import string
import textwrap
from typing import TYPE_CHECKING
from typing import cast
import unicodedata

import torch
from torch._inductor.codegen.wrapper import (
    user_defined_triton_kernel_transitive_closure_source_code,
)
from torch._inductor.utils import triton_type

from ... import exc
from ...language import _decorators
from ...language.inline_triton_ops import _validate_args
from ...language.inline_triton_ops import inline_triton
from ...language.inline_triton_ops import triton_kernel
from .. import loop_dependency_checker
from ..ast_extension import convert
from ..ast_extension import create
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..host_function import HostFunction
from ..output_header import SOURCE_MODULE

if TYPE_CHECKING:
    from types import FunctionType

    from ..device_function import DeviceFunction
    from ..inductor_lowering import CodegenState


def _ensure_name(
    state: CodegenState,
    node: ast.AST,
    original: object,
) -> str:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_host_tensor"
    ):
        if not isinstance(original, torch.Tensor):
            raise exc.InvalidAPIUsage(
                "inline_triton host tensor placeholders must be torch.Tensor instances"
            )
        return state.device_function.tensor_arg(original).name
    if not isinstance(node, ast.AST):
        return repr(node)
    if isinstance(node, ast.Constant):
        return repr(node.value)
    if isinstance(original, torch.Tensor):
        try:
            tensor_arg = state.device_function.tensor_arg(original)
        except KeyError:
            pass
        else:
            return tensor_arg.name
    lifted = state.codegen.lift(node)
    assert isinstance(lifted, ast.Name)
    return lifted.id


def _format_triton_source(
    state: CodegenState,
    triton_source: str,
    args_obj: object,
    args_ast: object,
) -> str:
    source = textwrap.dedent(triton_source).strip()
    if not source:
        raise exc.InvalidAPIUsage("triton_source must contain code")

    if isinstance(args_obj, Mapping):
        if not isinstance(args_ast, dict):
            raise exc.InvalidAPIUsage(
                "inline_triton expects a dict literal when args is a mapping"
            )
        assert args_obj.keys() == args_ast.keys()
        format_args: dict[str, str] = {}
        for key in args_ast:
            format_args[key] = _ensure_name(
                state,
                args_ast[key],
                args_obj[key],
            )
        try:
            return source.format(**format_args)
        except (KeyError, IndexError, ValueError) as exc_value:
            raise exc.InvalidAPIUsage(
                f"Failed to format triton_source with mapping args: {exc_value}"
            ) from exc_value

    if isinstance(args_obj, Sequence) and not isinstance(args_obj, (str, bytes)):
        if not isinstance(args_ast, (ast.List, ast.Tuple, list, tuple)):
            raise exc.InvalidAPIUsage(
                "inline_triton expects a list/tuple literal when args is a sequence"
            )
        arg_nodes = (
            args_ast.elts
            if isinstance(args_ast, (ast.List, ast.Tuple))
            else list(args_ast)
        )
        names = [
            _ensure_name(state, node, arg)
            for node, arg in zip(arg_nodes, args_obj, strict=False)
        ]
        try:
            expected_len = len(args_obj)
        except TypeError:  # pragma: no cover - defensive
            expected_len = len(names)
        if expected_len != len(names):
            raise exc.InvalidAPIUsage(
                "inline_triton sequence args must be provided as a literal"
            )
        try:
            return source.format(*names)
        except (IndexError, ValueError) as exc_value:
            raise exc.InvalidAPIUsage(
                f"Failed to format triton_source with positional args: {exc_value}"
            ) from exc_value

    raise exc.InvalidAPIUsage("inline_triton args must be a tuple/list or a mapping")


def _parse_inline_module(source: str, kind: str) -> ast.Module:
    try:
        return ast.parse(source)
    except SyntaxError as error:
        raise exc.InvalidAPIUsage(f"Failed to parse {kind}: {error}") from error


def _parse_triton_source(
    module: ast.Module,
    require_expression: bool,
) -> tuple[list[ast.stmt], ast.AST | None]:
    if not module.body:
        raise exc.InvalidAPIUsage("triton_source must contain code")

    *prefix, last = module.body
    converted_prefix = [cast("ast.stmt", convert(stmt)) for stmt in prefix]

    if isinstance(last, ast.Expr):
        return converted_prefix, convert(last.value)

    if require_expression:
        raise exc.InvalidAPIUsage(
            "The last line of triton_source must be an expression when output_like is provided"
        )

    converted_prefix.append(cast("ast.stmt", convert(last)))
    return converted_prefix, None


def _normalize_output_ast(output_ast: object) -> list[ast.AST]:
    if isinstance(output_ast, (ast.Tuple, ast.List)):
        return [cast("ast.AST", elem) for elem in output_ast.elts]
    if isinstance(output_ast, (tuple, list)):
        nodes: list[ast.AST] = []
        for elem in output_ast:
            if not isinstance(elem, ast.AST):
                raise exc.InvalidAPIUsage(
                    "output_like literal must reference tensors directly"
                )
            nodes.append(elem)
        return nodes
    if isinstance(output_ast, ast.AST):
        return [output_ast]
    raise exc.InvalidAPIUsage(
        "output_like must be provided as a tensor or tuple/list literal"
    )


def _collect_output_metadata(
    output_like: object,
    output_ast: object,
) -> tuple[list[torch.dtype], list[ast.AST], bool]:
    if output_like is None:
        return [], [], False
    if isinstance(output_like, torch.Tensor):
        return [output_like.dtype], _normalize_output_ast(output_ast), False
    if isinstance(output_like, Sequence) and not isinstance(output_like, (str, bytes)):
        if not output_like:
            raise exc.InvalidAPIUsage("output_like sequence must not be empty")
        ast_nodes = _normalize_output_ast(output_ast)
        dtypes: list[torch.dtype] = []
        for i, item in enumerate(output_like):
            if not isinstance(item, torch.Tensor):
                raise exc.InvalidAPIUsage(
                    f"output_like[{i}] must be a torch.Tensor, got {type(item)}"
                )
            dtypes.append(item.dtype)
        if len(dtypes) != len(ast_nodes):
            raise exc.InvalidAPIUsage(
                "output_like literal must match the structure passed into inline_triton"
            )
        return dtypes, ast_nodes, True
    raise exc.InvalidAPIUsage(
        "output_like must be a tensor or a sequence of tensors or None"
    )


def _ensure_triton_jit_decorator(func_def: ast.FunctionDef) -> ast.FunctionDef:
    has_jit = any(
        (isinstance(d, ast.Attribute) and d.attr == "jit")
        or (isinstance(d, ast.Name) and d.id == "triton")
        or (
            isinstance(d, ast.Call)
            and isinstance(d.func, ast.Attribute)
            and d.func.attr == "jit"
        )
        for d in func_def.decorator_list
    )
    if has_jit:
        return func_def
    decorator = CompileEnvironment.current().backend.helper_decorator
    func_def.decorator_list.insert(0, cast("ast.expr", expr_from_string(decorator)))
    return func_def


def _triton_kernel_source(
    triton_source_or_fn: object, *, register_origin: bool = True
) -> tuple[str, str | None]:
    """Resolve the inline source exactly as the ordinary emitter does."""
    from triton import JITFunction

    if isinstance(triton_source_or_fn, str):
        candidate = textwrap.dedent(triton_source_or_fn).strip()
        # If looks like a bare identifier (function name), resolve from kernel globals
        if (
            candidate
            and candidate.isidentifier()
            and "\n" not in candidate
            and "def " not in candidate
        ):
            hf = HostFunction.current()
            if register_origin:
                hf.global_scope_origin("")
                module_obj = hf.global_imports[SOURCE_MODULE].value
                module_scope = cast("dict[str, object]", module_obj.__dict__)
            else:
                # global_scope_origin registers this same dictionary when
                # the emitter actually visits the inline call.
                module_scope = cast("FunctionType", hf.fn).__globals__
            fn_obj = module_scope[candidate]
            func_obj = fn_obj if inspect.isfunction(fn_obj) else fn_obj.fn  # type: ignore[attr-defined]
            func_obj_typed: FunctionType = cast("FunctionType", func_obj)
            jit_fn = (
                fn_obj
                if isinstance(fn_obj, JITFunction)
                else getattr(fn_obj, "fn", None)
            )
            assert isinstance(jit_fn, JITFunction)
            src = user_defined_triton_kernel_transitive_closure_source_code(jit_fn)
            base_name_hint = func_obj_typed.__name__
        else:
            src = candidate
            base_name_hint = None
    else:
        # Expect a function object (already unwrapped by to_fake)
        func_obj = triton_source_or_fn
        func_obj_typed: FunctionType = cast("FunctionType", func_obj)
        assert isinstance(func_obj, JITFunction)
        src = user_defined_triton_kernel_transitive_closure_source_code(func_obj)
        base_name_hint = func_obj_typed.__name__
    return src, base_name_hint


def _inline_source_names(module: ast.Module) -> set[str]:
    """Return the names Python resolves, including f-strings and normalized identifiers."""
    names: set[str] = set()
    for node in ast.walk(module):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.arg, ast.keyword)) and (argument := node.arg):
            names.add(argument)
        elif isinstance(node, ast.alias):
            names.add(node.asname or node.name.partition(".")[0])
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
        elif (
            isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar))
            and node.name
        ):
            names.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names.add(node.rest)
    return names


def inline_module_names(function: DeviceFunction) -> frozenset[str]:
    """All user names a scan helper must avoid, including later inline calls."""
    owner = function.codegen.device_function
    cached = owner._inline_module_names
    if cached is not None:
        return cached
    names: set[str] = set()
    seen: set[str] = set()
    for info in owner.codegen.codegen_graphs:
        if info.graph.find_nodes(op="call_function", target=inline_triton):
            # Mark our own AST references until the raw format fields have
            # their real device expressions. This also keeps the attribute
            # probe a private named helper if a raw local will shadow hasattr.
            owner._has_raw_inline = True
            names.add("hasattr")
        for node in info.graph.find_nodes(op="call_function", target=triton_kernel):
            argument = node.args[0] if node.args else node.kwargs["triton_source_or_fn"]
            if isinstance(argument, torch.fx.Node):
                argument = argument.meta["val"]
            source, _ = _triton_kernel_source(argument, register_origin=False)
            if source not in seen:
                seen.add(source)
                names.update(
                    _inline_source_names(
                        _parse_inline_module(source, "triton_kernel source")
                    )
                )
    result = frozenset(names)
    owner._inline_module_names = result
    return result


def raw_inline_can_bind(function: DeviceFunction, name: str) -> bool:
    """Whether one of the kernel's ``hl.inline_triton`` snippets can bind
    ``name``, read from its template before the fields are formatted, so
    that a snippet that code generation formats later counts as well.  The
    fields become device names and constants, so a snippet can bind
    ``name`` where its template, whose identifiers Python reads in NFKC
    form, holds it as a word, or where a field can build part of a name:
    one with a format spec, a conversion, an index or an attribute, or one
    beside an identifier character or another field.  A source that is not
    a string, or a template that ``str.format`` cannot parse (whose
    formatting reports the error), counts as able to."""
    pattern = re.compile(rf"\b{re.escape(name)}\b")
    for info in function.codegen.device_function.codegen.codegen_graphs:
        for node in info.graph.find_nodes(op="call_function", target=inline_triton):
            source = node.args[0] if node.args else node.kwargs.get("triton_source")
            if (
                not isinstance(source, str)
                or pattern.search(unicodedata.normalize("NFKC", source))
                or _a_field_can_build_a_name(source)
            ):
                return True
    return False


def _a_field_can_build_a_name(template: str) -> bool:
    """Whether a replacement field of ``template``, parsed as ``str.format``
    parses it, can build part of a name (``raw_inline_can_bind``)."""

    def joins(char: str) -> bool:
        return bool(char) and any(
            f"a{form}".isidentifier()
            for form in (char, unicodedata.normalize("NFKC", char))
        )

    try:
        pieces = list(string.Formatter().parse(template))
    except ValueError:
        return True
    for index, (literal, field, spec, conversion) in enumerate(pieces):
        if field is None:
            continue
        after = pieces[index + 1] if index + 1 < len(pieces) else ("", None, "", None)
        if (
            spec
            or conversion is not None
            or "." in field
            or "[" in field
            or joins(literal[-1:])
            or (not literal and index > 0)
            or joins(after[0][:1])
            or (not after[0] and after[1] is not None)
        ):
            return True
    return False


def _get_or_add_triton_function_preamble(
    state: CodegenState, triton_source_or_fn: object
) -> str:
    """
    Parse a @triton.jit function definition from source and add it once to the
    device function preamble. Returns the (possibly renamed) function name to call.
    """
    src, base_name_hint = _triton_kernel_source(triton_source_or_fn)
    if not src:
        raise exc.InvalidAPIUsage("triton_kernel source must contain a function")

    module = _parse_inline_module(src, "triton_kernel source")
    func_defs = [node for node in module.body if isinstance(node, ast.FunctionDef)]
    if not func_defs:
        raise exc.InvalidAPIUsage(
            "triton_kernel expects at least one function definition"
        )
    fn_def = cast("ast.FunctionDef", convert(func_defs[0]))
    fn_def = _ensure_triton_jit_decorator(fn_def)

    # Cache to avoid duplicate definitions
    cache_name = "_added_triton_kernel_defs"
    added: dict[str, str] = getattr(state.device_function, cache_name, {})

    # Use the function name plus source as key to avoid collisions on same name different body
    # Use function name if available, else the parsed name
    parsed_name = fn_def.name
    if base_name_hint and isinstance(base_name_hint, str):
        parsed_name = base_name_hint

    key = f"{parsed_name}:{src}"
    if key in added:
        return added[key]

    # Ensure uniqueness of function name in module scope
    unique_name = state.device_function.new_var(parsed_name)
    fn_def.name = unique_name

    # Add global constants first (they need to be defined before functions)
    for node in module.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            state.codegen.module_statements.append(cast("ast.stmt", convert(node)))

    # Define the main Triton function at module scope
    state.codegen.module_statements.append(fn_def)

    # Add helper functions (remaining function definitions after the first)
    for node in func_defs[1:]:
        helper_fn = cast("ast.FunctionDef", convert(node))
        helper_fn = _ensure_triton_jit_decorator(helper_fn)
        state.codegen.module_statements.append(helper_fn)

    added[key] = unique_name
    setattr(state.device_function, cache_name, added)
    return unique_name


def _emit_output_assertions(
    state: CodegenState,
    result_name: str,
    dtypes: list[torch.dtype],
    output_nodes: list[ast.AST],
    is_multi: bool,
) -> None:
    if not dtypes:
        return

    if not is_multi:
        lhs = expr_from_string(f"{result_name}.dtype")
        rhs = expr_from_string(triton_type(dtypes[0]))
        msg = ast.Constant(
            value=f"inline_triton output dtype mismatch; expected {dtypes[0]}"
        )
        state.add_statement(
            statement_from_string(
                "tl.static_assert({lhs} == {rhs}, {msg})", lhs=lhs, rhs=rhs, msg=msg
            )
        )
        shape_lhs = expr_from_string(f"{result_name}.shape")
        shape_rhs = expr_from_string("{value}.shape", value=output_nodes[0])
        shape_msg = ast.Constant(value="inline_triton output shape mismatch")
        state.add_statement(
            statement_from_string(
                "tl.static_assert({lhs} == {rhs}, {msg})",
                lhs=shape_lhs,
                rhs=shape_rhs,
                msg=shape_msg,
            )
        )
        return

    count_msg = ast.Constant(value=f"inline_triton expected {len(dtypes)} outputs")
    state.add_statement(
        statement_from_string(
            "tl.static_assert(len({result}) == {count}, {msg})",
            result=expr_from_string(result_name),
            count=ast.Constant(value=len(dtypes)),
            msg=count_msg,
        )
    )

    for index, dtype in enumerate(dtypes):
        lhs = expr_from_string(f"{result_name}[{index}].dtype")
        rhs = expr_from_string(triton_type(dtype))
        msg = ast.Constant(
            value=f"inline_triton output {index} dtype mismatch; expected {dtype}"
        )
        state.add_statement(
            statement_from_string(
                "tl.static_assert({lhs} == {rhs}, {msg})",
                lhs=lhs,
                rhs=rhs,
                msg=msg,
            )
        )
        shape_lhs = expr_from_string(f"{result_name}[{index}].shape")
        shape_rhs = expr_from_string("{value}.shape", value=output_nodes[index])
        shape_msg = ast.Constant(value=f"inline_triton output {index} shape mismatch")
        state.add_statement(
            statement_from_string(
                "tl.static_assert({lhs} == {rhs}, {msg})",
                lhs=shape_lhs,
                rhs=shape_rhs,
                msg=shape_msg,
            )
        )


@_decorators.codegen(inline_triton, "triton")
def _(state: CodegenState) -> ast.AST | list[ast.AST]:
    loop_dependency_checker.emit_intra_loop_raw_barrier(state)
    triton_source = state.proxy_arg(0)
    args_obj = state.proxy_arg(1)
    output_like = state.proxy_arg(2)

    if not isinstance(triton_source, str):  # defensive; validated earlier
        raise exc.InvalidAPIUsage(
            f"triton_source must be a string, got {type(triton_source)}"
        )

    formatted = _format_triton_source(
        state,
        triton_source,
        args_obj,
        state.ast_args[1],
    )

    module = _parse_inline_module(formatted, "triton_source")
    state.device_function.codegen.device_function._raw_inline_names.update(
        _inline_source_names(module)
    )
    statements, result_expr = _parse_triton_source(
        module, require_expression=output_like is not None
    )
    for stmt in statements:
        state.add_statement(stmt)

    if output_like is None:
        if result_expr is not None:
            state.add_statement(create(ast.Expr, value=result_expr))
        return create(ast.Constant, value=None)

    result_name = state.device_function.new_var("inline_triton_result")
    assign = create(
        ast.Assign,
        targets=[create(ast.Name, id=result_name, ctx=ast.Store())],
        value=result_expr,
    )
    state.add_statement(assign)

    dtypes, output_nodes, is_multi = _collect_output_metadata(
        output_like, state.ast_args[2]
    )
    _emit_output_assertions(state, result_name, dtypes, output_nodes, is_multi)

    if is_multi:
        return [expr_from_string(f"{result_name}[{i}]") for i in range(len(dtypes))]

    return expr_from_string(result_name)


@_decorators.codegen(triton_kernel, "triton")
def _(state: CodegenState) -> ast.AST | list[ast.AST]:
    loop_dependency_checker.emit_intra_loop_raw_barrier(state)
    triton_source_or_fn = state.proxy_arg(0)
    args_obj = state.proxy_arg(1)
    output_like = state.proxy_arg(2)

    if not (
        isinstance(triton_source_or_fn, str) or inspect.isfunction(triton_source_or_fn)
    ):
        raise exc.InvalidAPIUsage(
            f"triton_kernel expects a string source or a function, got {type(triton_source_or_fn)}"
        )
    _validate_args(args_obj)

    # Install the Triton function into preamble (once) and get the callable name
    fn_name = _get_or_add_triton_function_preamble(state, triton_source_or_fn)

    # Resolve argument names similar to inline_triton formatting
    call_args_src = ""
    if isinstance(state.ast_args[1], dict):
        kw_pairs: list[str] = []
        mapping = cast("Mapping[str, object]", args_obj)
        for key, node in state.ast_args[1].items():
            kw_pairs.append(f"{key}=" + _ensure_name(state, node, mapping[key]))
        call_args_src = ", ".join(kw_pairs)
    else:
        if not isinstance(state.ast_args[1], (ast.List, ast.Tuple, list, tuple)):
            raise exc.InvalidAPIUsage(
                "triton_kernel expects a literal list/tuple for positional args"
            )
        arg_nodes = (
            state.ast_args[1].elts
            if isinstance(state.ast_args[1], (ast.List, ast.Tuple))
            else list(state.ast_args[1])
        )
        names = [
            _ensure_name(state, node, arg)
            for node, arg in zip(
                arg_nodes, cast("Sequence[object]", args_obj), strict=False
            )
        ]
        call_args_src = ", ".join(names)

    call_expr = expr_from_string(f"{fn_name}({call_args_src})")

    if output_like is None:
        state.add_statement(create(ast.Expr, value=call_expr))
        return create(ast.Constant, value=None)

    result_name = state.device_function.new_var("triton_kernel_result")
    assign = create(
        ast.Assign,
        targets=[create(ast.Name, id=result_name, ctx=ast.Store())],
        value=call_expr,
    )
    state.add_statement(assign)

    dtypes, output_nodes, is_multi = _collect_output_metadata(
        output_like, state.ast_args[2]
    )
    _emit_output_assertions(state, result_name, dtypes, output_nodes, is_multi)

    if is_multi:
        return [expr_from_string(f"{result_name}[{i}]") for i in range(len(dtypes))]
    return expr_from_string(result_name)
