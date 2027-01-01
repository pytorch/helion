"""Triton-backend codegen for the ops defined in ``helion.language.inline_triton_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "triton")``
registrations; ``inline_triton_ops`` imports it at the bottom so registration
keeps the same eager timing as before.
"""

from __future__ import annotations

import ast
import builtins
from collections.abc import Mapping
from collections.abc import Sequence
import dis
import hashlib
import inspect
from itertools import starmap
import math
import re
import string
import symtable
import textwrap
from types import CodeType
from types import FunctionType
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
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
from ..ast_extension import ExtendedAST
from ..ast_extension import convert
from ..ast_extension import create
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..ast_read_writes import HELION_PRIVATE_GLOBALS_ATTR
from ..ast_read_writes import binding_names
from ..compile_environment import CompileEnvironment
from ..host_function import HostFunction
from ..output_code_utils import inlined_module_body
from ..output_header import SOURCE_MODULE
from .loop_starts import InlineStatement
from .loop_starts import is_arithmetic

if TYPE_CHECKING:
    from collections.abc import Iterator

    from triton.runtime.jit import JITFunction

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


def _device_helper_calls(roots: Sequence[ast.AST | None]) -> Iterator[ast.Call]:
    for root in roots:
        if root is None:
            continue
        for node in ast.walk(root):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "helion_triton_helpers"
            ):
                yield node


def protect_device_helpers(body: list[ast.stmt], function: DeviceFunction) -> None:
    """Keep generated calls qualified through scheduling, which knows
    their effects. After formatting the snippets, reserve module aliases
    against their actual names. A scheduler can hoist a snippet's binding
    and pass the local to an outlined function as an argument.
    """
    module = "helion_triton_helpers"
    if module not in binding_names(ast.Module(body, [])) and not any(
        module in args for _, args, _, _ in function.triton_outlined_helpers
    ):
        return
    aliases: dict[str, str] = {}
    for call in _device_helper_calls(body):
        if isinstance(call, ExtendedAST) and call._plan is inline_triton:
            continue
        assert isinstance(call.func, ast.Attribute)
        helper = call.func.attr
        if helper not in aliases:
            name = f"_helion_{helper}"
            aliases[helper] = function.reserve_module_helper_name(
                name,
                f"{name}_",
                protect_device_helpers,
                source_names=inline_module_names(function).union(
                    function._raw_inline_names, function.codegen._extra_params
                ),
            )
            function.codegen.ensure_module_statements(
                f"{aliases[helper]} = {module}.{helper}"
            )
        call.func = ast.copy_location(
            ast.Name(id=aliases[helper], ctx=ast.Load()), call.func
        )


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


def _ensure_triton_jit_decorator(
    func_def: ast.FunctionDef, decorator: str, imported: set[str]
) -> None:
    for d in func_def.decorator_list:
        target = d.func if isinstance(d, ast.Call) else d
        if (
            isinstance(target, ast.Attribute)
            and target.attr in ("jit", "constexpr_function")
            or isinstance(target, ast.Name)
            and target.id in imported
        ):
            return
    func_def.decorator_list.insert(0, ast.Name(id=decorator, ctx=ast.Load()))


def _dtype_expression(dtype: object) -> str | None:
    import triton.language as tl

    # dtype.name can be "fp16" or even "pointer<int32>". Neither
    # yields a valid Python reference to the object.
    if isinstance(dtype, tl.pointer_type):
        element = _dtype_expression(dtype.element_ty)
        if element is not None:
            return (
                f"tl.pointer_type({element}, {dtype.address_space!r}, {dtype.const!r})"
            )
    for name, value in vars(tl).items():
        if type(value) is type(dtype) and value == dtype:
            return f"tl.{name}"
    return None


def _constant_expression(value: object, private: dict[int, str]) -> str | None:
    """Python source for copied literal defaults and module constants."""
    import triton.language as tl

    if id(value) in private:
        return private[id(value)]
    if isinstance(value, tl.constexpr):
        inner = _constant_expression(value.value, private)
        return None if inner is None else f"tl.constexpr({inner})"
    if isinstance(value, tl.dtype):
        return _dtype_expression(value)
    if isinstance(value, float) and not math.isfinite(value):
        return f"float({repr(value)!r})"
    if type(value) in (bool, int, float, str, type(None)):
        return repr(value)
    if type(value) in (tuple, list):
        items = []
        for item in cast("Sequence[object]", value):
            text = _constant_expression(item, private)
            if text is None:
                return None
            items.append(text)
        if isinstance(value, list):
            return f"[{', '.join(items)}]"
        return "(" + "".join(f"{item}," for item in items) + ")"
    return None


def _copy_defaults(
    entry: ast.FunctionDef, fn: FunctionType, private: dict[int, str]
) -> None:
    """Defaults are evaluated outside fn, so bytecode has no LOAD_GLOBAL
    for them. Copy the actual values of literal and constexpr defaults.
    """

    def literal(value: object, original: ast.expr) -> ast.expr:
        text = _constant_expression(value, private)
        return original if text is None else ast.parse(text, mode="eval").body

    args = entry.args
    defaults = fn.__defaults__ or ()
    if len(defaults) == len(args.defaults):
        args.defaults = list(
            starmap(literal, zip(defaults, args.defaults, strict=True))
        )
    kw = fn.__kwdefaults__ or {}
    args.kw_defaults = [
        literal(kw[param.arg], expr) if expr is not None and param.arg in kw else expr
        for param, expr in zip(args.kwonlyargs, args.kw_defaults, strict=True)
    ]


def jit_source(kernel: JITFunction) -> str:
    """Copy the names of each JIT dependency from *its* globals.

    Inductor exports a single flat module, dropping later bindings of a
    name. Two imported helpers can have both the same name and a different
    SCALE. Collect each helper's direct bindings separately, giving them
    private spellings where we combine the sources.
    """
    from triton import JITFunction
    import triton.language as tl
    from triton.runtime import jit
    from triton.runtime.interpreter import InterpretedFunction

    from ...autotuner.aot_compile import _rename_module_name

    # Older Triton releases have no separate constexpr function class.
    helper_types = (
        JITFunction,
        InterpretedFunction,
        getattr(jit, "ConstexprFunction", JITFunction),
    )

    def globals_read(fn: FunctionType) -> dict[str, Any]:
        scope = fn.__globals__
        # A constexpr helper can read a module name solely in a
        # generator, lambda or nested function. Those have their own code.
        reads = {}
        codes = [fn.__code__]
        while codes:
            code = codes.pop()
            codes.extend(c for c in code.co_consts if isinstance(c, CodeType))
            for inst in dis.get_instructions(code):
                if inst.opname == "LOAD_GLOBAL" and inst.argval in scope:
                    reads[inst.argval] = scope[inst.argval]
        return reads

    def dependencies(scope: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in scope.items() if isinstance(v, helper_types)}

    # Keep the exporter responsible for rendering constants and imports on
    # each PyTorch version. Hide JIT dependencies in a copy of the globals:
    # each such dependency gets its own visit below.
    functions: list[ast.FunctionDef] = []
    bindings: list[ast.stmt] = []
    private: dict[int, str] = {}
    names = set()
    pending: list[Any] = [kernel]
    graph = {}
    while pending:
        obj = pending.pop()
        if id(obj) in graph:
            continue
        fn = JITFunction(obj.fn) if isinstance(obj, InterpretedFunction) else obj
        scope = globals_read(fn.fn)
        children = dependencies(scope)
        defaults = [*(fn.fn.__defaults__ or ()), *(fn.fn.__kwdefaults__ or {}).values()]
        pending.extend(d for d in defaults if isinstance(d, helper_types))
        for child in children:
            scope.pop(child)
        # Remove dtypes and constexpr values before Inductor formats
        # pointer types as Python identifiers, including inside tuples.
        constant_defs = []
        for name, value in list(scope.items()):
            # The outer code object's co_names does not describe imports
            # read only by nested scopes. Keep module aliases explicit.
            if inspect.ismodule(value) and name not in ("triton", "tl"):
                constant_defs.extend(
                    ast.parse(f"import {value.__name__} as {name}").body
                )
                scope.pop(name)
                continue
            if (
                isinstance(value, (tl.dtype, tl.constexpr))
                or name not in fn.fn.__code__.co_names
            ) and (expr := _constant_expression(value, private)) is not None:
                constant_defs.extend(ast.parse(f"{name} = {expr}").body)
                scope.pop(name)
        scope["__annotations__"] = fn.fn.__globals__.get("__annotations__", {})
        direct = FunctionType(fn.fn.__code__, scope, closure=fn.fn.__closure__)
        proxy = SimpleNamespace(
            fn=direct, src=fn.src, __name__=fn.__name__, __module__=fn.__module__
        )
        module = _parse_inline_module(
            user_defined_triton_kernel_transitive_closure_source_code(proxy),
            "triton_kernel source",
        )
        module.body.extend(constant_defs)
        graph[id(obj)] = (fn, children, module)
        pending.extend(reversed(list(children.values())))
        names.update(_inline_source_names(module))

    def unique(base: str) -> str:
        name = f"_helion_dep_{base}"
        while name in names:
            name += "_"
        names.add(name)
        return name

    for key, (fn, _, _) in graph.items():
        private[key] = fn.__name__ if fn is kernel else unique(fn.__name__)
    for key, (fn, children, module) in graph.items():
        entry = module.body[0]
        assert isinstance(entry, ast.FunctionDef)
        entry.name = private[key]
        if fn is not kernel:
            if isinstance(fn, JITFunction):
                decorator = "triton.jit(noinline=True)" if fn.noinline else "triton.jit"
            else:
                decorator = "triton.constexpr_function"
            entry.decorator_list.insert(0, ast.parse(decorator, mode="eval").body)
        renames = {k: private[id(child)] for k, child in children.items()}
        for stmt in module.body[1:]:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    original = alias.asname or alias.name
                    alias.asname = renames[original] = unique(original)
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                target = (
                    stmt.targets[0] if isinstance(stmt, ast.Assign) else stmt.target
                )
                assert isinstance(target, ast.Name)
                renames[target.id] = target.id = unique(target.id)
            bindings.append(stmt)
        if renames:
            # A constexpr helper can contain arbitrary nested Python
            # functions. Reuse the standalone exporter's symbol-table walk.
            source = ast.unparse(entry)
            for original, replacement in renames.items():
                source = _rename_module_name(source, original, replacement)
            entry = ast.parse(source).body[0]
            assert isinstance(entry, ast.FunctionDef)
        _copy_defaults(entry, fn.fn, private)
        functions.append(entry)
    return ast.unparse(ast.Module(body=[*bindings, *functions], type_ignores=[]))


def _triton_kernel_source(
    triton_source_or_fn: object, *, register_origin: bool = True
) -> str:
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
            from triton.runtime.interpreter import InterpretedFunction

            fn_obj = module_scope[candidate]
            if isinstance(fn_obj, InterpretedFunction):
                return jit_source(JITFunction(fn_obj.fn))
            jit_fn = (
                fn_obj
                if isinstance(fn_obj, JITFunction)
                else getattr(fn_obj, "fn", None)
            )
            assert isinstance(jit_fn, JITFunction)
            return jit_source(jit_fn)
        return candidate
    assert isinstance(triton_source_or_fn, JITFunction)
    return jit_source(triton_source_or_fn)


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
            source = _triton_kernel_source(argument, register_origin=False)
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


def _order_forward_constants(module: ast.Module) -> None:
    """Retain the legacy hoist only where a definition needs a later constant.

    Inductor can print the entry before its constants. Moving *all* assignments
    ahead of the functions would evaluate alias = helper before helper exists.
    """

    def expressions(stmt: ast.stmt) -> list[ast.expr | None]:
        if isinstance(stmt, ast.FunctionDef):
            return [*stmt.decorator_list, *stmt.args.defaults, *stmt.args.kw_defaults]
        if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr)):
            return [stmt.value]
        return []

    constants: dict[str, ast.stmt] = {}
    for stmt in module.body:
        # Ask Python for the first binding, including imports and
        # walruses in defaults, decorators and assignment targets. Reads
        # inside function bodies must not affect definition order.
        if isinstance(stmt, ast.AnnAssign) and stmt.value is None:
            # A bare annotation populates __annotations__ but does not
            # supply a value for a default or decorator to read.
            continue
        scope = symtable.symtable(ast.unparse(stmt), "<inline>", "exec")
        for symbol in scope.get_symbols():
            if symbol.is_assigned() or symbol.is_imported():
                constants.setdefault(symbol.get_name(), stmt)
    if not constants:
        return

    body: list[ast.stmt] = []
    seen = set()
    bound = set(vars(builtins)) | set(
        CompileEnvironment.current().backend.library_imports
    )

    def emit(stmt: ast.stmt) -> None:
        if stmt in seen:
            return
        seen.add(stmt)
        for expr in expressions(stmt):
            if expr is None:
                continue
            # A lambda or comprehension can bind a name that a later
            # definition uses too. Only hoist reads of module names.
            tables = [symtable.symtable(ast.unparse(expr), "<inline>", "eval")]
            while tables:
                table = tables.pop()
                tables.extend(table.get_children())
                for symbol in table.get_symbols():
                    key = symbol.get_name()
                    if (
                        symbol.is_global()
                        and symbol.is_referenced()
                        and key not in bound
                        and key in constants
                    ):
                        emit(constants[key])
        body.append(stmt)
        if isinstance(stmt, ast.FunctionDef):
            bound.add(stmt.name)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            bound.update(
                alias.asname or alias.name.partition(".")[0] for alias in stmt.names
            )

    for stmt in module.body:
        emit(stmt)
    module.body = body


def _prepare_definitions(module: ast.Module, names: set[str], decorator: str) -> str:
    """Keep definition-time defaults and distinct JIT function identities."""

    def fresh(base: str) -> str:
        while base in names:
            base += "_"
        names.add(base)
        return base

    entry_def = next(n for n in module.body if isinstance(n, ast.FunctionDef))
    _order_forward_constants(module)
    body: list[ast.stmt] = []
    entry = fresh("_helion_entry")
    imported = {"triton"}
    # Triton excludes some imported builtins and globals used only in
    # defaults from its cache key. Put the full fragment's identity in
    # the JIT-visible source, even when there are no defaults.
    digest = hashlib.sha256(ast.unparse(module).encode()).hexdigest()[:20]
    defined: set[str] = set()
    for stmt in module.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module in (
            "triton",
            "triton.experimental.gluon",
            "triton.runtime.jit",
        ):
            imported.update(
                alias.asname or alias.name
                for alias in stmt.names
                if alias.name in ("jit", "constexpr_function")
            )
        if not isinstance(stmt, ast.FunctionDef):
            body.append(stmt)
            continue
        _ensure_triton_jit_decorator(stmt, decorator, imported)
        # Triton's interpreter recompiles a function with its final globals.
        # Evaluate defaults once, before a def such as max(x, n=max(...))
        # hides the builtin or a later alias replaces an earlier helper.

        def snapshot(value: ast.expr) -> ast.expr:
            if isinstance(value, ast.Constant):
                return value
            key = fresh("_helion_default")
            body.append(ast.Assign(targets=[ast.Name(key, ast.Store())], value=value))
            return ast.Name(key, ast.Load())

        # Python evaluates decorators top to bottom before defaults,
        # then applies them bottom to top after creating the function.
        if stmt.args.defaults or any(stmt.args.kw_defaults):
            stmt.decorator_list = [snapshot(d) for d in stmt.decorator_list]
        stmt.args.defaults = [snapshot(value) for value in stmt.args.defaults]
        stmt.args.kw_defaults = [
            snapshot(value) if value is not None else None
            for value in stmt.args.kw_defaults
        ]
        # A string literal after the first statement contributes to
        # Triton's source hash without changing __name__ or __doc__.
        stmt.body.insert(1, ast.Expr(ast.Constant(f"Helion inline source {digest}")))
        if stmt.name in defined:
            # Keep __name__ and the spelling the interpreter looks up.
            # Triton mangles the qualified name, which must be unique
            # even when an alias retains a previous definition.
            qualify = fresh("_helion_qualify")
            body.extend(
                ast.parse(
                    f"def {qualify}(fn):\n"
                    f"    fn.__qualname__ += '.{qualify}'\n"
                    "    return fn"
                ).body
            )
            stmt.decorator_list.append(ast.Name(qualify, ast.Load()))
        defined.add(stmt.name)
        body.append(stmt)
        if stmt is entry_def:
            body.append(
                ast.Assign(
                    targets=[ast.Name(entry, ast.Store())],
                    value=ast.Name(stmt.name, ast.Load()),
                )
            )
    module.body = body
    ast.fix_missing_locations(module)
    return entry


def _inline_module(state: CodegenState, module: ast.Module, name: str) -> None:
    """Define a fragment with its own globals and export just its entry.

    The function body stays in the generated file for Triton's source
    inspection. Running its code with FunctionType gives both native and
    interpreted helpers the fragment's imports and globals, including names
    bound after the entry. A Python closure only works on native Triton.
    """
    backend = CompileEnvironment.current().backend
    # Keep module-level bindings in source order, including changes to
    # earlier constants. Do not silently compile a different program if a
    # fragment depends on arbitrary top-level control flow.
    for stmt in module.body:
        if isinstance(stmt, ast.ImportFrom) and (
            stmt.level or any(alias.name == "*" for alias in stmt.names)
        ):
            raise exc.InvalidAPIUsage(
                "triton_kernel requires absolute imports with explicit names"
            )
        if isinstance(stmt, ast.Expr) and isinstance(
            stmt.value, (ast.Constant, ast.NamedExpr)
        ):
            continue
        if not isinstance(
            stmt,
            (
                ast.FunctionDef,
                ast.Assign,
                ast.AnnAssign,
                ast.AugAssign,
                ast.Import,
                ast.ImportFrom,
                ast.Pass,
            ),
        ):
            raise exc.InvalidAPIUsage(
                f"Unsupported top-level statement in triton_kernel source: {type(stmt).__name__}"
            )
    names = _inline_source_names(module)
    # The interpreter looks for triton.language even on pure arithmetic.
    bindings = {"tl": "tl"}
    reads = {
        n.id
        for n in ast.walk(module)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    bindings.update((key, key) for key in backend.library_imports if key in reads)
    decorator = "_helion_jit"
    while decorator in names:
        decorator += "_"
    names.add(decorator)
    bindings[decorator] = backend.helper_decorator
    entry = _prepare_definitions(module, names, decorator)

    constructor = state.device_function.reserve_module_helper_name(
        "_helion_function_type", "_helion_inline_function_type", _inline_module
    )
    state.codegen.ensure_module_statements(
        f"from types import FunctionType as {constructor}", generated_helpers=True
    )
    factory = ast.parse("def factory(): pass").body[0]
    assert isinstance(factory, ast.FunctionDef)
    factory.name = state.device_function.reserve_module_helper_name(
        f"_define_{name}", f"_make_{name}", _inline_module
    )
    # This function runs in another module. Inductor must not replace
    # names in its body with placeholders from the surrounding module.
    setattr(factory, HELION_PRIVATE_GLOBALS_ATTR, True)
    factory.body = [
        *inlined_module_body(module, name),
        ast.Return(value=ast.Name(id=entry, ctx=ast.Load())),
    ]
    state.codegen.module_statements.append(ast.fix_missing_locations(factory))
    scope = ", ".join(f"{key!r}: {value}" for key, value in bindings.items())
    assignment = statement_from_string(
        f"{name} = {constructor}({factory.name}.__code__, {{'__name__': {factory.name}.__name__, {scope}}})()"
    )
    # Parsing lost the reserved name markers. Restore them so a later raw
    # snippet can still force the generated identifiers to change.
    for node in ast.walk(assignment):
        if isinstance(node, ast.Name):
            if node.id == name:
                node.id = name
            elif node.id == constructor:
                node.id = constructor
            elif node.id == factory.name:
                node.id = factory.name
    state.codegen.module_statements.append(assignment)
    state.codegen.module_statements.append(
        ast.fix_missing_locations(
            ast.Delete(targets=[ast.Name(factory.name, ast.Del())])
        )
    )


def _get_or_add_triton_function_preamble(
    state: CodegenState, triton_source_or_fn: object
) -> str:
    """
    Parse a @triton.jit function definition from source and add it once to the
    device function preamble. Returns the (possibly renamed) function name to call.
    """
    src = _triton_kernel_source(triton_source_or_fn)
    if not src:
        raise exc.InvalidAPIUsage("triton_kernel source must contain a function")

    module = _parse_inline_module(src, "triton_kernel source")
    func_defs = [node for node in module.body if isinstance(node, ast.FunctionDef)]
    if not func_defs:
        raise exc.InvalidAPIUsage(
            "triton_kernel expects at least one function definition"
        )
    entry = func_defs[0].name
    owner = state.codegen.device_function
    unique_name = owner.reserve_module_helper_name(
        f"_helion_inline_{entry}",
        f"_helion_inline_entry_{entry}",
        (_inline_module, src),
        source_names=inline_module_names(owner),
    )
    if src not in owner.inline_triton_sources:
        owner.inline_triton_sources.add(src)
        _inline_module(state, module, unique_name)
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
    function = state.device_function.codegen.device_function
    names = _inline_source_names(module)
    function._raw_inline_names.update(names)
    statements, result_expr = _parse_triton_source(
        module, require_expression=output_like is not None
    )
    if (
        "helion_triton_helpers" in names
        and CompileEnvironment.current().backend_name in ("triton", "tileir")
    ):
        # Keep the snippet's own calls intact even if another snippet binds
        # the module name. ExtendedAST carries this mark through outlining.
        for call in _device_helper_calls((*statements, result_expr)):
            assert isinstance(call, ExtendedAST)
            call._plan = inline_triton
    if statements or not is_arithmetic(cast("ast.expr", result_expr)):
        function.has_snippet_beyond_arithmetic = True
    for stmt in statements:
        for part in ast.walk(stmt):
            if isinstance(part, ast.stmt):
                assert isinstance(part, ExtendedAST)
                part._plan = InlineStatement()
        state.add_statement(stmt)

    if output_like is None:
        if result_expr is not None:
            expression = create(ast.Expr, value=result_expr, _plan=InlineStatement())
            state.add_statement(expression)
        return create(ast.Constant, value=None)

    result_name = state.device_function.new_var("inline_triton_result")
    assign = create(
        ast.Assign,
        targets=[create(ast.Name, id=result_name, ctx=ast.Store())],
        value=result_expr,
    )
    if any(isinstance(node, ast.NamedExpr) for node in ast.walk(assign)):
        assert isinstance(assign, ExtendedAST)
        assign._plan = InlineStatement()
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
    assert isinstance(call_expr, ast.Call) and isinstance(call_expr.func, ast.Name)
    # Restore the reserved marker as in _inline_module.
    call_expr.func.id = fn_name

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
