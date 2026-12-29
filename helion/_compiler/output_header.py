from __future__ import annotations

import ast
import builtins
from typing import TYPE_CHECKING

from .. import exc
from .ast_read_writes import HELION_PRIVATE_GLOBALS_ATTR
from .ast_read_writes import ReadWrites

if TYPE_CHECKING:
    from types import FunctionType

SOURCE_MODULE: str = "_source_module"
HOST_SOURCE_CALL_ATTR = "_helion_host_source_call"

# Default library imports (Triton backend).
# When a CompileEnvironment is active, get_needed_imports() and reserved_names()
# will use the backend's library_imports instead.
library_imports: dict[str, str] = {
    "math": "import math",
    "operator": "import operator",
    "torch": "import torch",
    "helion": "import helion",
    "hl": "import helion.language as hl",
    "triton": "import triton",
    "tl": "import triton.language as tl",
    "triton_helpers": "from torch._inductor.runtime import triton_helpers",
    "tl_math": "from torch._inductor.runtime.triton_helpers import math as tl_math",
    "libdevice": "from torch._inductor.runtime.triton_compat import libdevice",
    "_helion_tensor_descriptor": "from triton.tools.tensor_descriptor import TensorDescriptor as _helion_tensor_descriptor",
    "_default_launcher": "from helion.runtime import default_launcher as _default_launcher",
}

disallowed_names: dict[str, None] = dict.fromkeys(
    [
        SOURCE_MODULE,
        "_launcher",
        "_default_launcher",
        "_default_pallas_launcher",
        "_default_cute_launcher",
        "_MAX_ACTIVE_CLUSTERS",
        "_NUM_SM",
        "_NUM_XCDS",
    ]
)


def _active_library_imports() -> dict[str, str]:
    """Return the library imports for the active backend, or the default."""
    from .compile_environment import CompileEnvironment
    from .compile_environment import NoCurrentEnvironment

    try:
        return CompileEnvironment.current().backend.library_imports
    except NoCurrentEnvironment:
        return library_imports


def get_needed_import_lines(root: ast.AST) -> list[str]:
    """Return the list of import statements needed by the given AST.

    Unlike ``get_needed_imports``, this returns individual import strings
    without ``from __future__`` or surrounding whitespace, one per line of
    the header a kernel's source starts with.
    """
    imports = _active_library_imports()
    rw = ReadWrites.from_ast(root)
    return [imports[name] for name in imports if name in rw.reads]


def get_needed_imports(root: ast.AST) -> str:
    """
    Generate the necessary import statements based on the variables read in the given AST.

    This function analyzes the provided Abstract Syntax Tree (AST) to determine which
    library imports are required based on the variables that are read. It then constructs
    and returns the corresponding import statements.

    Args:
        root: The root AST node to analyze.

    Returns:
        A string containing the required import statements, separated by newlines.
    """
    result = get_needed_import_lines(root)
    newline = "\n"
    return f"from __future__ import annotations\n\n{newline.join(result)}\n\n"


def assert_no_conflicts(fn: FunctionType) -> None:
    """
    Check for naming conflicts between the function's arguments and reserved names.

    This function verifies that the names used in the provided function do
    not conflict with any reserved names used in the library imports. If
    a conflict is found, an exception is raised.

    Args:
        fn: The function to check for naming conflicts.

    Raises:
        helion.exc.NamingConflict: If a naming conflict is detected.
    """
    for name in fn.__code__.co_varnames:
        if name in library_imports:
            raise exc.NamingConflict(name)
    for name in fn.__code__.co_names:
        if name in library_imports and name in fn.__globals__:
            if fn.__globals__[name] is not library_import_value(name):
                raise exc.NamingConflict(name)
        if name in disallowed_names:
            raise exc.NamingConflict(name)
    if fn.__code__.co_freevars:
        raise exc.ClosuresNotSupported(fn.__code__.co_freevars)


def library_import_value(
    name: str, imports: dict[str, str] = library_imports
) -> object:
    """The value ``imports[name]`` binds ``name`` to."""
    scope: dict[str, object] = {}
    exec(imports[name], scope)
    return scope[name]


def reserved_names() -> list[str]:
    """
    Retrieve a list of reserved names used in the library imports.

    Returns:
        A list of reserved names used in the library imports.
    """
    return [*_active_library_imports()]


def _names(root: ast.AST, *, bindings_only: bool = False) -> set[str]:
    """Names used anywhere under root, including bindings stored as strings."""
    names: set[str] = set()
    for node in ast.walk(root):
        if isinstance(node, ast.Name):
            if not bindings_only or isinstance(node.ctx, (ast.Store, ast.Del)):
                names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.alias):
            names.add(node.asname or node.name.partition(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.ExceptHandler)):
            if node is not root and node.name is not None:
                names.add(node.name)
    return names


def _unused_name(module: ast.Module, name: str) -> str:
    taken = _names(module)
    while name in taken:
        name += "_"
    return name


def protect_kernel_names(module: ast.Module, name: str) -> None:
    """Resolve collisions after lowering, including backend-specific imports.

    Keep the device name that launchers and workers look up. A native helper
    is called or read through an attribute, whereas the device function is
    passed to a launcher and can have metadata assigned to it.
    """
    device = f"_helion_{name}"
    conflicts = [
        alias
        for stmt in module.body
        if isinstance(stmt, (ast.Import, ast.ImportFrom))
        for alias in stmt.names
        if (alias.asname or alias.name) == device
    ]
    if conflicts:
        helper = _unused_name(module, f"{device}_helper")
        for alias in conflicts:
            alias.asname = helper
        for stmt in module.body:
            if getattr(stmt, HELION_PRIVATE_GLOBALS_ATTR, False):
                continue
            for node in ast.walk(stmt):
                if isinstance(node, ast.Call):
                    ref = node.func
                elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                    ref = node.value
                else:
                    continue
                if isinstance(ref, ast.Name) and ref.id == device:
                    ref.id = helper

    for host in module.body:
        if not isinstance(host, ast.FunctionDef) or host.name != name:
            continue
        _protect_host_builtins(module, host)
        break


def _protect_host_builtins(module: ast.Module, host: ast.FunctionDef) -> None:
    shadowed = _names(host, bindings_only=True) & vars(builtins).keys()
    if not shadowed:
        return
    # Leave source expressions (including calls of callable arguments)
    # alone. Only the compiler's calls have to bypass a local binding.
    alias_name = None

    def qualify(ref: ast.expr) -> ast.expr:
        nonlocal alias_name
        if not isinstance(ref, ast.Name) or ref.id not in shadowed:
            return ref
        if alias_name is None:
            alias_name = _unused_name(module, "_host_builtins")
        return ast.Attribute(
            value=ast.Name(id=alias_name, ctx=ast.Load()),
            attr=ref.id,
            ctx=ast.Load(),
        )

    for stmt in host.body:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and not getattr(node, HOST_SOURCE_CALL_ATTR, False)
            ):
                # A generated scalar box reads the builtin type as
                # well, e.g. isinstance(float, float) for an argument
                # named float. The value argument keeps its spelling.
                if node.func.id == "isinstance" and len(node.args) == 2:
                    node.args[1] = qualify(node.args[1])
                node.func = qualify(node.func)
    if alias_name is not None:
        position = next(
            (
                i
                for i, stmt in enumerate(module.body)
                if not isinstance(stmt, ast.ImportFrom) or stmt.module != "__future__"
            ),
            len(module.body),
        )
        module.body.insert(
            position,
            ast.Import(names=[ast.alias(name="builtins", asname=alias_name)]),
        )
