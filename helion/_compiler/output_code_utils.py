"""Dependency-free ("standalone") output code for :meth:`BoundKernel.to_code`.

By default ``to_code`` returns code that still imports ``helion`` at runtime (for
the launcher and a few ``helion.runtime.*`` helpers). Passing
:class:`~helion.runtime.kernel.OutputCodeOptions` with ``allow_helion_deps=False``
instead yields a self-contained module whose only dependencies are ``torch`` + the
backend DSL (e.g. ``triton``) -- so clients can check in a helion-generated kernel
without taking on helion as a dependency.

This module holds the backend-neutral machinery. :func:`build_dependency_free_code`
is an AST transform over ``to_code``'s ``body_root`` (run before it is unparsed): it
drops the helion imports (from ``import_lines``) and prepends -- as AST statements --
the dependency-free launcher inlined as a local ``helion.runtime`` shim (so the
body's verbatim ``helion.runtime.<fn>(...)`` calls resolve without the real package)
plus any in-kernel runtime helpers the body references (via
``Backend.embedded_helper_source``). The per-backend launcher info lives on the
backend classes (``Backend.dependency_free_launcher_info`` in
:mod:`helion._compiler.backend`). Backends that need workload-specific native
launch wrappers can instead implement ``Backend.build_standalone_code``.
"""

from __future__ import annotations

import ast
import builtins
import dis
import inspect
import itertools
import symtable
from types import CodeType
from typing import TYPE_CHECKING
from typing import Any

from .._utils import cdiv
from .._utils import next_power_of_2
from .backend import dedupe_preserve_order
from .backend import read_launcher_source
from .output_header import _unused_name

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence
    from types import FunctionType

    from ..runtime.config import Config
    from ..runtime.kernel import BoundKernel
    from ..runtime.kernel import OutputCodeOptions
    from .backend import LauncherInfo


_SHIM_DOC = (
    "Inlined dependency-free Helion runtime shim -- this file does NOT need the real "
    "helion package. The generated kernel below is emitted verbatim, so it still "
    "calls the runtime helpers as ``helion.runtime.<fn>(...)``; those resolve against "
    "the ``helion`` namespace built from this function. The launcher is inlined in "
    "this private scope so its symbols can never collide with the kernel name."
)


def compiled_scopes(source: str) -> Iterator[CodeType]:
    scopes = [compile(source, "<standalone>", "exec", dont_inherit=True)]
    while scopes:
        scope = scopes.pop()
        yield scope
        scopes.extend(code for code in scope.co_consts if isinstance(code, CodeType))


def _is_class_scope(scope: CodeType) -> bool:
    return scope.co_name != "<module>" and not (scope.co_flags & inspect.CO_OPTIMIZED)


def _class_bindings_at_load(
    scope: CodeType, instructions: list[dis.Instruction]
) -> dict[int, frozenset[str]]:
    """Names bound on every incoming path through a class body."""
    by_offset = {instruction.offset: instruction for instruction in instructions}
    following = {a.offset: b.offset for a, b in itertools.pairwise(instructions)}
    exception_entries = getattr(dis.Bytecode(scope), "exception_entries", ())
    jump_opcodes = set(dis.hasjabs) | set(dis.hasjrel)
    no_fallthrough = {
        "JUMP",
        "JUMP_ABSOLUTE",
        "JUMP_BACKWARD",
        "JUMP_BACKWARD_NO_INTERRUPT",
        "JUMP_FORWARD",
        "JUMP_NO_INTERRUPT",
        "RAISE_VARARGS",
        "RERAISE",
        "RETURN_CONST",
        "RETURN_VALUE",
    }
    entry = instructions[0].offset
    states: dict[int, frozenset[str]] = {entry: frozenset()}
    pending = [entry]

    def propagate(target: int, names: frozenset[str]) -> None:
        current = states.get(target)
        incoming = names if current is None else current & names
        if incoming != current:
            states[target] = incoming
            pending.append(target)

    while pending:
        offset = pending.pop()
        instruction = by_offset[offset]
        before = states[offset]
        after = before
        name = instruction.argval
        if instruction.opname == "SETUP_ANNOTATIONS":
            after = before | {"__annotations__"}
        elif isinstance(name, str):
            if instruction.opname == "STORE_NAME":
                after = before | {name}
            elif instruction.opname == "DELETE_NAME":
                after = before - {name}
        if instruction.opcode in jump_opcodes and isinstance(name, int):
            # Python 3.10 encodes exception handlers as setup jumps.
            propagate(
                name, frozenset() if instruction.opname.startswith("SETUP_") else after
            )
        if offset in following and instruction.opname not in no_fallthrough:
            propagate(following[offset], after)
        for handler in exception_entries:
            if handler.start <= offset < handler.end:
                propagate(handler.target, before)
    return states


def global_name_accesses(scope: CodeType) -> Iterator[tuple[str, str | None]]:
    """Yield global reads and any attributes immediately accessed on them."""
    instructions = list(dis.get_instructions(scope))
    bindings = (
        _class_bindings_at_load(scope, instructions) if _is_class_scope(scope) else {}
    )
    # Keep prefix offsets for control flow above, but pair each load with
    # the operation it feeds even when its operand needs more than one byte.
    operations = (op for op in instructions if op.opname != "EXTENDED_ARG")
    for load, following in itertools.pairwise(operations):
        name = load.argval
        if not isinstance(name, str):
            continue
        if load.opname == "LOAD_GLOBAL" or (
            load.opname == "LOAD_NAME" and name not in bindings.get(load.offset, ())
        ):
            attribute = following.argval
            yield (
                name,
                (
                    attribute
                    if following.opname in ("LOAD_ATTR", "LOAD_METHOD")
                    and isinstance(attribute, str)
                    else None
                ),
            )


def class_fallback_reads(source: str) -> dict[tuple[str, int], set[str]]:
    """Names a class body can read from the module at runtime."""
    fallbacks = {}
    if "class" not in source:
        return fallbacks
    for scope in compiled_scopes(source):
        if not _is_class_scope(scope):
            continue
        fallbacks[scope.co_name, scope.co_firstlineno] = {
            name for name, _ in global_name_accesses(scope)
        }
    return fallbacks


# The functions of the ``helion`` package that the host code of a kernel may
# call. An export keeps that code as the user wrote it, so the ``helion``
# namespace of the export has to hold the ones that it calls.
_HOST_FUNCTIONS = (cdiv, next_power_of_2)


def host_functions_read(body: ast.AST) -> list[Callable[..., object]]:
    """The functions of ``_HOST_FUNCTIONS`` that ``body`` reads from the name
    ``helion`` (``helion.cdiv``)."""
    read = {
        node.attr
        for node in ast.walk(body)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "helion"
    }
    return [fn for fn in _HOST_FUNCTIONS if fn.__name__ in read]


def build_dependency_free_code(
    bound: BoundKernel[Any],
    options: OutputCodeOptions,
    import_lines: list[str],
    body_root: ast.Module,
) -> ast.Module:
    """Rewrite ``to_code``'s split output into a self-contained (helion-free) module.

    An optional AST processing step over ``body_root``, run before it is unparsed: it
    mutates ``import_lines`` in place (drops the helion imports, adds ``types`` for
    the shim) and prepends -- as AST statements -- the inlined ``helion.runtime``
    shim and any in-kernel runtime helpers the body references (topk /
    compact-worklist). Returns ``body_root`` so :meth:`BoundKernel.to_code` unparses
    it in the shared path.

    Torch-tensor only; ``jax_fn`` is handled by :func:`build_jax_fn_module`.
    """
    backend = bound.env.backend
    # CuTe builds launch wrappers from bound inputs; other backends use the shim below.
    specialized = backend.build_standalone_code(bound, import_lines, body_root)
    if specialized is not None:
        return specialized
    info = backend.dependency_free_launcher_info
    kernel_name = bound.kernel.name
    # Remember the import even if this export replaces it with an
    # embedded helper. to_code scopes the module after embedding.
    scoped = needs_kernel_scope(ast.parse("\n".join(import_lines)), kernel_name)
    _reject_body_helion_imports(body_root, kernel_name)
    embedded = backend.embedded_helper_source(ast.unparse(body_root))
    import_lines[:] = dedupe_preserve_order(
        [imp for imp in import_lines if not imports_helion(ast.parse(imp))]
        + ["import types"]
    )
    preamble: list[ast.stmt] = _runtime_shim_statements(info, body_root)
    if embedded:
        preamble += ast.parse(embedded).body
    body_root.body[:0] = preamble
    ast.fix_missing_locations(body_root)
    if not scoped:
        _check_kernel_name_not_shadowed(body_root, import_lines, kernel_name)
    return body_root


def capture_jax_launch_metadata(
    bound: BoundKernel[Any], config: Config | dict[str, object]
) -> object:
    """Capture ``to_code(jax_fn=True)`` launch metadata (Pallas only) -- the one
    non-AST step: the backend compiles the kernel and runs a capturing launch on real
    tensors, so this must be called *outside* the fake-tensor env. The result feeds
    :func:`build_jax_fn_module`."""
    return bound.env.backend.capture_jax_launch_metadata(bound, config)


def build_jax_fn_module(
    bound: BoundKernel[Any],
    options: OutputCodeOptions,
    import_lines: list[str],
    body_root: ast.Module,
    meta: object,
) -> ast.Module:
    """Rewrite ``body_root`` into the jax-native standalone module (AST in, AST out).

    An optional AST processing step for ``to_code(jax_fn=True)``: the emitted
    entrypoint operates on ``jax.Array`` inputs. Orthogonal to ``allow_helion_deps``:
    ``False`` inlines the launch core (``jax`` the only runtime dependency), ``True``
    imports it from helion (``jax`` + ``helion``). ``meta`` is the pre-captured value
    from :func:`capture_jax_launch_metadata`; ``import_lines`` is mutated in place to
    the jax import set. Pallas only.
    """
    return bound.env.backend.build_jax_fn_code(
        body_root, import_lines, meta, allow_helion_deps=options.allow_helion_deps
    )


def _reject_body_helion_imports(body_root: ast.Module, kernel_name: str) -> None:
    """Raise if the body AST imports helion anywhere (an in-kernel helper the
    standalone can't satisfy). Module-level helion imports are handled separately
    (dropped from ``import_lines``); this walks the body for a stray one."""
    for node in ast.walk(body_root):
        if isinstance(node, ast.Import) and any(
            "helion" in alias.name for alias in node.names
        ):
            _raise_needs_helion(kernel_name)
        if (
            isinstance(node, ast.ImportFrom)
            and node.module is not None
            and "helion" in node.module
        ):
            _raise_needs_helion(kernel_name)


def _raise_needs_helion(kernel_name: str) -> None:
    raise NotImplementedError(
        f"cannot export {kernel_name!r} without helion deps: the generated kernel "
        "still imports helion in its body (an in-kernel runtime helper is not "
        "inlined yet)."
    )


def dependency_free_runtime_names(info: LauncherInfo) -> list[str]:
    return dedupe_preserve_order(
        [*info.runtime_helper_names, info.launcher_symbol, "_grid_range_length"]
    )


def _runtime_shim_statements(info: LauncherInfo, body: ast.AST) -> list[ast.stmt]:
    """The dependency-free launcher inlined as a local ``helion.runtime`` shim,
    returned as AST statements to prepend to the module body.

    The launcher is inlined inside ``_make_helion_runtime``
    (:func:`private_module_statements`), so none of its symbols
    (``get_num_sm``, ``default_launcher``, ...) land at module level where they
    could clash with the generated kernel, and re-exported as ``helion.runtime``
    so the body's verbatim ``helion.runtime.<fn>(...)`` calls resolve against it.
    The functions of ``helion`` itself that ``body`` calls (``helion.cdiv``)
    are inlined in the same way and set on the namespace.
    """
    from ..runtime import _grid_range_length

    functions = host_functions_read(body)
    host_namespace: list[ast.stmt] = []
    namespace = "helion = types.SimpleNamespace(runtime=_make_helion_runtime())\n"
    if functions:
        host_namespace = private_module_statements(
            "\n".join(inspect.getsource(fn) for fn in functions)
            + "\nruntime = _make_helion_runtime()\n",
            "_make_helion_namespace",
            ["runtime", *(fn.__name__ for fn in functions)],
        )
        namespace = "helion = _make_helion_namespace()\n"
    module = ast.parse(
        f"{namespace}{info.launcher_alias} = helion.runtime.{info.launcher_symbol}\n"
    )
    return [
        *private_module_statements(
            read_launcher_source(info.launcher_module)
            + "\n"
            + inspect.getsource(_grid_range_length),
            "_make_helion_runtime",
            dependency_free_runtime_names(info),
            doc=_SHIM_DOC,
            bind_builtins=True,
        ),
        *host_namespace,
        *module.body,
    ]


def private_module_statements(
    source: str,
    factory: str,
    exports: Sequence[str],
    doc: str | None = None,
    *,
    bind_builtins: bool = False,
) -> list[ast.stmt]:
    """Module ``source`` inlined into a private function ``factory`` that
    returns its ``exports`` on a ``types.SimpleNamespace``, as AST statements:
    none of its names land at module level, where they could clash with the
    generated kernel.

    Built by editing the AST: everything but the module docstring and
    ``from __future__`` (illegal inside a function) is spliced into the
    function, the module's own imports becoming function-local imports, and
    its ``global`` declarations become ``nonlocal`` (its module-level state is
    a local of ``factory`` once inlined).

    ``bind_builtins``: ``factory`` starts by importing every builtin that
    ``source`` reads (``builtins_read``), so its functions find them in its
    scope rather than in the module's globals, where the generated kernel,
    defined after the call of ``factory`` under its own name, hides the
    builtin of that name (a kernel named ``type`` or ``enumerate``).  Only
    for host code: Triton looks a name of a ``triton.jit`` function up in
    its globals and closure before its own builtins, and would take a
    builtin found there for its device function of that name (``min``,
    ``max``, ``print``).  The host code of a module inlined at module level
    (the launcher slice of Pallas's pure-JAX module) does not go through a
    factory, and is not bound.
    """
    source_ast = ast.parse(source)
    statements = [
        stmt
        for stmt in source_ast.body
        if not _is_future_import(stmt) and not _is_docstring_expr(stmt)
    ]
    global_to_nonlocal = _GlobalToNonlocal(set(_module_level_names(source_ast)))
    statements = [global_to_nonlocal.visit(stmt) for stmt in statements]
    if bind_builtins and (names := builtins_read(source)):
        statements.insert(
            0,
            ast.ImportFrom(
                module="builtins",
                names=[ast.alias(name=name) for name in names],
                level=0,
            ),
        )
    module = ast.parse(f"def {factory}():\n    return types.SimpleNamespace()\n")
    make_fn = module.body[0]
    assert isinstance(make_fn, ast.FunctionDef)
    return_stmt = make_fn.body[0]
    assert isinstance(return_stmt, ast.Return)
    namespace_call = return_stmt.value
    assert isinstance(namespace_call, ast.Call)
    make_fn.body = [
        *([ast.Expr(ast.Constant(doc))] if doc is not None else []),
        *statements,
        return_stmt,
    ]
    namespace_call.keywords = [
        ast.keyword(arg=name, value=ast.Name(id=name, ctx=ast.Load()))
        for name in exports
    ]
    ast.fix_missing_locations(module)
    return module.body


def inlined_module_statements(source: str, name: str) -> list[ast.stmt]:
    """Module ``source`` inlined as a module object ``name`` of its own, as
    AST statements, for generated code that needs the module itself and not
    some of its names on a namespace: the device helpers that a Triton
    kernel calls.

    The module's statements become the body of a function ``_define_<name>``
    that declares every name they bind ``global``: the names that Python's
    symbol table has as assigned or imported in the module's own scope
    (definitions, assignments, imports, loop and ``with`` targets, also under
    an ``if``).  The function is never called: its code runs once with the
    new module's namespace for its globals, and the function is deleted.  So
    the names land in that module and not in the generated one, where they
    could clash with the kernel, and every function of the source has the
    module's namespace for its globals, as in the imported module: a helper
    finds the module's imports and its other functions there.  (In the
    factory of :func:`private_module_statements` it would find them in a
    closure, which Triton's compiler follows and its CPU interpreter does
    not.)
    """
    module = ast.parse(
        f"def _define_{name}():\n"
        "    pass\n"
        f"{name} = types.ModuleType({name!r})\n"
        f"types.FunctionType(_define_{name}.__code__, vars({name}))()\n"
        f"del _define_{name}\n"
    )
    define = module.body[0]
    assert isinstance(define, ast.FunctionDef)
    define.body = inlined_module_body(ast.parse(source), name) or define.body
    ast.fix_missing_locations(module)
    return module.body


def inlined_module_body(module: ast.Module, name: str) -> list[ast.stmt]:
    """Move a module body into a function run with its own globals.

    Keep the module bindings global even inside the function so Triton's
    interpreter and native compiler see the same dependencies.
    """
    statements = [
        _UnannotatedModuleScope().visit(stmt)
        for stmt in module.body
        if not _is_future_import(stmt) and not _is_docstring_expr(stmt)
    ]
    scope = symtable.symtable(
        ast.unparse(ast.Module(body=statements, type_ignores=[])), name, "exec"
    )
    names = sorted(
        symbol.get_name()
        for symbol in scope.get_symbols()
        if symbol.is_assigned() or symbol.is_imported()
    )
    return [*([ast.Global(names=names)] if names else []), *statements]


def _bind_entry(define: FunctionType) -> Callable[[FunctionType], FunctionType]:
    """Run the definitions and the entry point with the same private globals."""
    from types import FunctionType

    public = define.__globals__
    scope = public.copy()
    FunctionType(define.__code__, scope)()
    public.update(scope)

    def bind(fn: FunctionType) -> FunctionType:
        entry = FunctionType(fn.__code__, scope, fn.__name__, fn.__defaults__)
        entry.__kwdefaults__ = fn.__kwdefaults__
        entry.__annotations__ = fn.__annotations__
        return entry

    return bind


def scope_kernel_globals(module: ast.Module, name: str) -> ast.Module:
    """Keep the public entry out of the globals seen by compiled functions.

    Backend preprocessors can insert builtin calls absent from the AST. Leave
    those names unbound, so even a JIT with its own builtins resolves them as
    usual. Keep the real host definition and signature at module level. Its
    decorator expression runs before its defaults, so they see the device
    definitions and the launcher. The module and host globals both expose
    the same device functions to launchers and precompile workers.
    """
    index, host = next(
        (i, stmt)
        for i, stmt in enumerate(module.body)
        if isinstance(stmt, ast.FunctionDef) and stmt.name == name
    )
    imports = list(
        itertools.takewhile(
            lambda stmt: isinstance(stmt, (ast.Import, ast.ImportFrom)), module.body
        )
    )
    definitions = ast.Module(body=module.body[len(imports) : index], type_ignores=[])
    binder = ast.parse(inspect.getsource(_bind_entry)).body[0]
    define = ast.parse("def _kernel_definitions(): pass").body[0]
    assert isinstance(binder, ast.FunctionDef)
    assert isinstance(define, ast.FunctionDef)
    binder.name = _unused_name(module, "_bind_entry")
    define.name = _unused_name(module, "_kernel_definitions")
    define.body = inlined_module_body(definitions, name) or define.body
    # ast.unparse writes the lines after the first of a docstring verbatim.
    # Move those lines in with the function, or a JIT that dedents its
    # source (including the docstring) will still see an indented def.
    for node in ast.walk(define):
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            doc = node.body[0]
            if (
                isinstance(doc, ast.Expr)
                and isinstance(doc.value, ast.Constant)
                and isinstance(doc.value.value, str)
            ):
                doc.value.value = doc.value.value.replace("\n", "\n    ")
    host.decorator_list.append(
        ast.parse(f"{binder.name}({define.name})", mode="eval").body
    )
    module.body = [*imports, binder, define, host, *module.body[index + 1 :]]
    return ast.fix_missing_locations(module)


def needs_kernel_scope(module: ast.Module, name: str) -> bool:
    return name in vars(builtins) or any(
        (alias.asname or alias.name.partition(".")[0]) == name
        for node in module.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    )


def unscoped_kernel_body(body: str, name: str) -> tuple[str, bool]:
    """Undo scope_kernel_globals for the AOT linker after splitting imports.

    Link the private definitions of all variants, then give the entire file
    a shared private namespace when publishing the dispatcher.
    """
    if not body.startswith("def _bind_entry"):
        return body, False
    tree = ast.parse(body)
    match tree.body:
        case [
            ast.FunctionDef(name=binder),
            ast.FunctionDef(name=define, body=definitions),
            ast.FunctionDef(
                name=entry,
                decorator_list=[
                    ast.Call(func=ast.Name(id=bind), args=[ast.Name(id=argument)])
                ],
            ) as host,
            *rest,
        ] if entry == name and binder == bind and define == argument:
            host.decorator_list.clear()
            if isinstance(definitions[0], ast.Global):
                definitions = definitions[1:]
            tree.body = [*definitions, host, *rest]
            return ast.unparse(tree), True
        case _:
            return body, False


class _UnannotatedModuleScope(ast.NodeTransformer):
    """A module-scope ``name: T = value`` as ``name = value`` (a bare
    ``name: T`` as ``pass``): a name that is declared ``global`` cannot be
    annotated.  A function's and a class's body are other scopes."""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        if node.value is None:
            return ast.copy_location(ast.Pass(), node)
        return ast.copy_location(
            ast.Assign(targets=[node.target], value=node.value), node
        )


def builtins_read(source: str) -> list[str]:
    """The public builtins that some scope of module ``source`` reads as a
    global (a name that no scope around the read binds) and that the module
    does not bind at its top level, sorted."""
    module = symtable.symtable(source, "<inlined>", "exec")
    bound = {symbol.get_name() for symbol in module.get_symbols() if symbol.is_local()}
    read: set[str] = set()
    tables = [module]
    while tables:
        table = tables.pop()
        tables.extend(table.get_children())
        read.update(
            symbol.get_name() for symbol in table.get_symbols() if symbol.is_global()
        )
    return sorted(
        name
        for name in read - bound
        if not name.startswith("_") and name in vars(builtins)
    )


def dependency_free_runtime_source(info: LauncherInfo, body: ast.AST) -> str:
    """Render the dependency-free runtime shim for ``body`` as module source."""
    module = ast.Module(body=_runtime_shim_statements(info, body), type_ignores=[])
    ast.fix_missing_locations(module)
    return ast.unparse(module)


def imports_helion(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == "helion" for alias in node.names):
                return True
        elif (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] == "helion"
        ):
            return True
    return False


def _is_future_import(node: ast.stmt) -> bool:
    """True for a ``from __future__ import ...`` statement."""
    return isinstance(node, ast.ImportFrom) and node.module == "__future__"


def _is_docstring_expr(node: ast.stmt) -> bool:
    """True for a bare string-literal statement (a module/function docstring)."""
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def _check_kernel_name_not_shadowed(
    body_root: ast.Module, import_lines: list[str], kernel_name: str
) -> None:
    """Ensure the kernel's host-wrapper is the only top-level binding of its name.

    Launcher helpers live inside ``_make_helion_runtime`` (a private scope), so a
    kernel named e.g. ``get_num_sm`` is fine. This only fires if the name still
    clashes with a genuine module-level symbol (an import, the shim, the device
    kernel) -- in which case we raise rather than emit a module whose later ``def``
    silently shadows the earlier binding.
    """
    import_names = (
        _module_level_names(ast.parse("\n".join(import_lines))) if import_lines else []
    )
    names = [*import_names, *_module_level_names(body_root)]
    if names.count(kernel_name) > 1:
        raise ValueError(
            f"cannot export kernel {kernel_name!r} without helion deps: its name "
            "collides with another top-level symbol in the generated module"
        )


def _module_level_names(tree: ast.Module) -> list[str]:
    """Top-level names a module binds (defs, classes, assignments, imports)."""
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            names.extend(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.append(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.extend((a.asname or a.name).split(".")[0] for a in node.names)
    return names


class _GlobalToNonlocal(ast.NodeTransformer):
    """Rewrite ``global X`` -> ``nonlocal X`` for names the shim inlines as
    ``_make_helion_runtime`` locals (the launcher's module-level state), so a
    nested launcher helper still rebinds the shared value rather than looking for a
    module global that no longer exists. Names not inlined as locals are left as
    ``global`` (there are none in the current launchers, but this stays correct)."""

    def __init__(self, local_names: set[str]) -> None:
        self._local_names = local_names

    def visit_Global(self, node: ast.Global) -> ast.stmt:
        if node.names and all(name in self._local_names for name in node.names):
            return ast.copy_location(ast.Nonlocal(names=node.names), node)
        return node
