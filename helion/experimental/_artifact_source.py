"""Export-time dependency checks for explicit Triton artifacts."""

from __future__ import annotations

import ast
import builtins
import symtable

from .._compiler.output_code_utils import _HOST_FUNCTIONS
from .._compiler.output_code_utils import _runtime_shim_statements
from .._compiler.output_code_utils import class_fallback_reads
from .._compiler.output_code_utils import dependency_free_runtime_names
from .._compiler.triton.backend import TritonBackend


def _artifact_scope(tree: ast.Module) -> ast.Module:
    """Show Python's symbol table only the globals of the artifact itself."""
    for index, node in enumerate(tree.body):
        if not (
            isinstance(node, ast.FunctionDef)
            and node.name == "_define_helion_triton_helpers"
        ):
            continue
        # The compiler runs this initializer with a private module dictionary.
        # Its global declarations neither read nor bind the kernel's globals.
        # Match the entire block, including how the initializer is invoked.
        canonical = TritonBackend()._device_helper_statements({None})
        end = index + len(canonical)
        block = tree.body[index:end]
        if [ast.dump(stmt) for stmt in block] == [ast.dump(stmt) for stmt in canonical]:
            # Only the module assignment survives the initializer and its del.
            bindings = [stmt for stmt in block if isinstance(stmt, ast.Assign)]
            return ast.Module(
                body=[*tree.body[:index], *bindings, *tree.body[end:]],
                type_ignores=[],
            )
    return tree


def _artifact_global_reads(table: symtable.SymbolTable) -> set[str]:
    """Use Python's scope analysis, including nested functions and defaults."""
    names = {
        symbol.get_name()
        for symbol in table.get_symbols()
        if symbol.is_global() and symbol.is_referenced()
    }
    for child in table.get_children():
        names.update(_artifact_global_reads(child))
    return names


def _artifact_annotation_reads(tree: ast.AST) -> set[str]:
    # Future/quoted annotations are absent from Python's runtime symbol table,
    # but may subsequently be evaluated by the backend or typing machinery.
    names: set[str] = set()
    pending = [(tree, False)]
    while pending:
        node, in_function = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            in_function = True
        elif isinstance(node, ast.ClassDef):
            in_function = False
        pending.extend((child, in_function) for child in ast.iter_child_nodes(node))
        annotation = None
        if isinstance(node, ast.arg) or (
            isinstance(node, ast.AnnAssign) and not in_function
        ):
            annotation = node.annotation
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            annotation = node.returns
        if annotation is None:
            continue
        for value in ast.walk(annotation):
            if isinstance(value, ast.Name):
                names.add(value.id)
            elif isinstance(value, ast.Constant) and isinstance(value.value, str):
                try:
                    expression = ast.parse(value.value, mode="eval")
                except SyntaxError:
                    continue
                names.update(
                    item.id
                    for item in ast.walk(expression)
                    if isinstance(item, ast.Name)
                )
    return names


def _artifact_runtime_nodes(tree: ast.Module) -> set[ast.AST]:
    """Recognize the exact compiler-owned runtime, including optional CUDA APIs."""

    canonical = _runtime_shim_statements(
        TritonBackend().dependency_free_launcher_info, tree
    )[0]
    return {
        child
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and ast.dump(node) == ast.dump(canonical)
        for child in ast.walk(node)
    }


def _check_artifact_helion_namespace(tree: ast.Module) -> None:
    """Reject references the inlined Helion namespace cannot satisfy."""

    info = TritonBackend().dependency_free_launcher_info
    runtime_names = set(dependency_free_runtime_names(info))
    host_names = {helper.__name__ for helper in _HOST_FUNCTIONS}
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Name)
            and node.id == "helion"
            and isinstance(node.ctx, ast.Load)
        ):
            continue
        attribute = parents.get(node)
        if isinstance(attribute, ast.Attribute) and attribute.value is node:
            if attribute.attr in host_names:
                continue
            if attribute.attr == "runtime":
                runtime_attribute = parents.get(attribute)
                if (
                    isinstance(runtime_attribute, ast.Attribute)
                    and runtime_attribute.value is attribute
                    and runtime_attribute.attr in runtime_names
                ):
                    continue
        raise ValueError(
            "artifact source uses an unsupported Helion namespace reference"
        )


def _check_artifact_torch_namespace(tree: ast.Module) -> None:
    # Library registrations are process-local and can extend existing namespaces.
    # Require direct Torch module references so a registry cannot escape via an alias.
    registries = {"ops", "_ops", "classes", "_classes"}
    torch_names = set()
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for alias in node.names:
            module = alias.name if isinstance(node, ast.Import) else node.module or ""
            parts = module.split(".")
            if parts[0] != "torch":
                continue
            if (
                len(parts) > 1
                and parts[1] in registries
                or module == "torch"
                and isinstance(node, ast.ImportFrom)
                and alias.name in registries
            ):
                raise ValueError("artifact source depends on a Torch operator registry")
            if isinstance(node, ast.Import) and (module == "torch" or not alias.asname):
                torch_names.add(alias.asname or "torch")
    for node, parent in parents.items():
        if (
            not isinstance(node, ast.Name)
            or not isinstance(node.ctx, ast.Load)
            or node.id not in torch_names
        ):
            continue
        if not isinstance(parent, ast.Attribute) or parent.value is not node:
            raise ValueError(
                "artifact source uses a Torch operator registry or indirect module access"
            )
        attribute: ast.AST | None = parent
        while isinstance(attribute, ast.Attribute):
            if attribute.attr in registries:
                raise ValueError("artifact source depends on a Torch operator registry")
            attribute = parents.get(attribute)


def close_artifact_source(source: str) -> str:
    """Require emitted artifact code to depend only on its declared runtimes.

    This checks the generated program, not equivalence to future executions of
    the original Python kernel. Torch, Triton and the standard-library modules
    used by native code generation are trusted runtime dependencies, as is the
    exact native launcher (whose optional residency checks use CUDA bindings).
    This is not a sandbox for untrusted source or a monkeypatched installation.
    """
    tree = ast.parse(source)
    _check_artifact_helion_namespace(tree)
    _check_artifact_torch_namespace(tree)
    runtime_nodes = _artifact_runtime_nodes(tree)
    scope = _artifact_scope(tree)
    source = ast.unparse(scope)
    table = symtable.symtable(source, "<helion-artifact>", "exec")
    class_reads = set().union(*class_fallback_reads(source).values())
    reads = _artifact_global_reads(table) | class_reads
    referenced = reads | _artifact_annotation_reads(scope)
    # These are dependencies of the emitted launcher/dispatcher, not an
    # allowlist of operations in the source Helion kernel.
    runtime_modules = {
        "__future__",
        "builtins",
        "collections",
        "contextvars",
        "functools",
        "inspect",
        "math",
        "operator",
        "torch",
        "triton",
        "types",
        "typing",
        "weakref",
    }
    dynamic_names = {
        "__import__",
        "__builtins__",
        "eval",
        "exec",
        "compile",
        "globals",
        "locals",
        "import_module",
        "load_module",
        "exec_module",
    }
    for node in ast.walk(tree):
        if node in runtime_nodes:
            continue
        if (
            (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and node.id in dynamic_names
            )
            or isinstance(node, ast.Attribute)
            and node.attr in dynamic_names
        ):
            raise ValueError("artifact source uses dynamic Python namespace access")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "vars"
            and not node.args
        ):
            raise ValueError("artifact source uses dynamic Python namespace access")
    for node in tuple(ast.walk(tree)):
        if node in runtime_nodes or not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        kept = []
        for alias in node.names:
            if alias.name in dynamic_names:
                raise ValueError("artifact source uses dynamic Python namespace access")
            module = alias.name if isinstance(node, ast.Import) else node.module or ""
            if alias.name == "*" or isinstance(node, ast.ImportFrom) and node.level:
                raise ValueError(
                    "artifact source cannot use relative or wildcard imports"
                )
            if module.split(".")[0] in runtime_modules:
                kept.append(alias)
                continue
            name = alias.asname or (
                alias.name.split(".")[0] if isinstance(node, ast.Import) else alias.name
            )
            # Only discard compiler-emitted top-level imports. Nested imports
            # are rejected conservatively; they may have runtime side effects.
            if node not in tree.body or name in referenced:
                raise ValueError(
                    f"artifact source depends on external module {module!r}"
                )
        if kept:
            node.names = kept
        else:
            tree.body.remove(node)
    closed = ast.unparse(tree) + "\n"
    # We removed only imports whose bindings are absent from referenced.
    bound = {
        symbol.get_name()
        for symbol in table.get_symbols()
        if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()
    }
    implicit = {
        "__name__",
        "__doc__",
        "__package__",
        "__file__",
        "__spec__",
        "__loader__",
        "__cached__",
    }
    missing = reads - bound - set(vars(builtins)) - implicit
    if missing:
        raise ValueError(
            f"artifact source has unbound global names: {', '.join(sorted(missing))}"
        )
    return closed
