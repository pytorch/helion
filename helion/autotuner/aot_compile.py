"""
AOT Standalone Compilation
==========================

Generates a standalone ``.py`` file from Helion kernels. Triton output has no
Helion dependency; backends without a dependency-free launcher export retain
that launcher import. The output contains generated kernel code and a heuristic
dispatcher.

Usage::

    python -m helion.autotuner.aot_runner --standalone \\
        -- python examples/aot_compile_example.py

Writes ``<source>_<kernel>_standalone.py`` next to each kernel source file.
Static dispatch keys include tensor dtype, shape, stride, and any descriptor
safety predicates relevant to the generated file, but never tensor contents.
Any tensor-derived value that affects generated code must therefore also be
exposed as a scalar/container argument or checked by the emitted runtime wrapper.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import importlib.util
import inspect
import logging
from pathlib import Path
import re
import symtable
import tempfile
import textwrap
from typing import TYPE_CHECKING

import torch

from .. import runtime
from .._compiler.backend_registry import get_backend_class
from .._compiler.backend_registry import list_backends
from .._compiler.compile_environment import (
    tensor_descriptor_runtime_alignment_signature,
)
from .._compiler.output_code_utils import _check_kernel_name_not_shadowed
from .._compiler.output_code_utils import _module_level_names
from .._compiler.output_code_utils import class_fallback_reads
from .._compiler.output_code_utils import dependency_free_runtime_names
from .._compiler.output_code_utils import dependency_free_runtime_source
from .._compiler.output_code_utils import host_functions_read
from .._compiler.output_code_utils import imports_helion
from .._compiler.output_code_utils import scope_kernel_globals
from .._compiler.output_code_utils import unscoped_kernel_body
from .._compiler.triton.backend import TritonBackend
from ..runtime.kernel import _dynamic_tensor_width_key
from ..runtime.kernel import _index_tensors
from ..runtime.kernel import _tensor_index_class

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator

    from ..runtime.structural_policy import StructuralPolicy
    from .aot_structural_export import RuntimeGuard
    from .aot_structural_export import SpecializedInputFacts

log: logging.Logger = logging.getLogger(__name__)


def _standalone_value_key(
    value: object, *, tensor_descriptor_guards: bool = False
) -> tuple[object, ...]:
    """Normalize one static call value into a deterministic literal-safe key."""
    if isinstance(value, torch.Tensor):
        result = (
            "tensor",
            str(value.dtype),
            tuple(value.shape),
            tuple(value.stride()),
        )
        if tensor_descriptor_guards:
            return (*result, *tensor_descriptor_runtime_alignment_signature(value))
        return result
    if value is None:
        return ("none",)
    if type(value) is bool:
        return ("bool", value)
    if type(value) is int:
        return ("int", value)
    if type(value) is float:
        # The binder compares the binary64 representation, including NaN payloads.
        from struct import pack

        return ("float", pack("!d", value))
    if type(value) is str:
        return ("str", value)
    if isinstance(value, torch.dtype):
        return ("dtype", str(value))
    if isinstance(value, torch.device):
        return ("device", str(value))
    if isinstance(value, tuple) and type(value) not in (tuple, torch.Size):
        # A caller can supply the actual wrapper while a standalone artifact
        # must remain importable without Helion. A wrapper already has its
        # defining module loaded; do not mistake a user tuple with a value field.
        from sys import modules

        constexpr = getattr(modules.get("helion.language.constexpr"), "ConstExpr", ())
        if isinstance(value, constexpr):
            return _standalone_value_key(
                value[0], tensor_descriptor_guards=tensor_descriptor_guards
            )
    if type(value) is tuple or type(value) is torch.Size:
        return (
            "tuple",
            tuple(
                _standalone_value_key(
                    item, tensor_descriptor_guards=tensor_descriptor_guards
                )
                for item in value
            ),
        )
    if type(value) is list:
        return (
            "list",
            tuple(
                _standalone_value_key(
                    item, tensor_descriptor_guards=tensor_descriptor_guards
                )
                for item in value
            ),
        )
    if type(value) is dict:
        items = [
            (
                _standalone_value_key(
                    key, tensor_descriptor_guards=tensor_descriptor_guards
                ),
                _standalone_value_key(
                    item, tensor_descriptor_guards=tensor_descriptor_guards
                ),
            )
            for key, item in value.items()
        ]
        return ("dict", tuple(sorted(items, key=repr)))
    raise TypeError(
        "standalone static dispatch does not support "
        f"{type(value).__qualname__} arguments"
    )


def _standalone_call_key(
    args: tuple[object, ...], *, tensor_descriptor_guards: bool = False
) -> tuple[object, ...]:
    """Return the static key for signature-normalized positional arguments."""
    return _standalone_value_key(
        args, tensor_descriptor_guards=tensor_descriptor_guards
    )


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _split_imports_and_body(code: str) -> tuple[list[str], str]:
    """Split generated Triton code into import lines and everything after."""
    lines = code.split("\n")
    imports: list[str] = []
    body_start = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(("from __future__", "import ", "from ")):
            imports.append(stripped)
            body_start = i + 1
        elif stripped == "" or stripped.startswith("#"):
            body_start = i + 1
        else:
            break
    return imports, "\n".join(lines[body_start:])


def _is_supported_helion_import(import_line: str) -> bool:
    """Whether an import matches the generated Triton wrapper contract."""
    return import_line in {
        "import helion",
        "from helion.runtime import default_launcher as _default_launcher",
        # The tensor maps of box-form prefetches and the device helpers,
        # inlined as ``to_code``'s Helion-free output does
        # (``TritonBackend.embedded_helper_source``).
        TritonBackend().library_imports["helion_tensor_maps"],
        TritonBackend().library_imports["helion_triton_helpers"],
    }


def _runtime_references(body: str) -> set[str]:
    """Collect direct ``helion.runtime.<name>`` references from generated code."""
    result: set[str] = set()
    for node in ast.walk(ast.parse(body)):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "runtime"
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == "helion"
        ):
            result.add(node.attr)
    return result


def _fresh_name(name: str, used: set[str]) -> str:
    while name in used:
        name += "_"
    used.add(name)
    return name


def _config_identifiers(bodies: Iterable[str]) -> set[str]:
    # With the future imports split off, annotations contribute their names too.
    return {
        name
        for body in bodies
        for table in _symbol_tables(body)
        for name in table.get_identifiers()
    }


def _rename_config_symbols(
    body: str,
    kernel_name: str,
    config_idx: int,
    used: set[str] | None = None,
    *,
    scoped: bool = False,
) -> str:
    """
    Rename module-level symbols so multiple configs coexist in one file.

    Rename the module-level host and device entry points, including
    references such as the wrapper's CuTe kernel attachments.
    ``_separate_config_names`` separates other bindings only when they differ.
    """
    suffix = f"_c{config_idx}"
    if used is None:
        used = _config_identifiers([body])
    # Dispatch looks up the host wrapper by this exact name.
    host_name = f"_{kernel_name}{suffix}"
    if host_name in used:
        raise ValueError(
            f"standalone AOT file: a name collides with the entry point {host_name!r}"
        )
    used.add(host_name)
    rename = {}
    if scoped:
        # Only the host definition and its attachments name this entry.
        # Reads in functions (even in the host itself) are of the builtin
        # or library import. Retargeting them would call the variant.
        tree = ast.parse(body)
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == kernel_name:
                stmt.name = host_name
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == kernel_name
                    ):
                        target.value.id = host_name
        body = ast.unparse(tree)
    else:
        rename[kernel_name] = host_name
    device_name = f"_helion_{kernel_name}"
    for name in _module_bindings(body):
        if name == device_name or name.startswith(f"{device_name}_"):
            rename[name] = _fresh_name(
                device_name + suffix + name[len(device_name) :], used
            )
    for old, new in rename.items():
        body = _rename_module_name(body, old, new)
    return body


def _postponed(body: str) -> tuple[str, str]:
    """
    ``body`` behind the future statement that the file starts with, and the
    name that the statement binds here, which is one that ``body`` does not
    hold. Under the statement an annotation is text: ``symtable`` has neither
    a scope nor a name for one, so the passes below see the code that the file
    runs, in every version of Python alike.
    """
    alias = "_annotations"
    while alias in body:
        alias += "_"
    return f"from __future__ import annotations as {alias}\n{body}", alias


def _symbol_tables(text: str) -> Iterator[symtable.SymbolTable]:
    """The symbol table of the module ``text``, then those of its nested scopes."""
    todo = [symtable.symtable(text, "<config>", "exec")]
    while todo:
        table = todo.pop()
        yield table
        todo.extend(table.get_children())


def _module_bindings(body: str) -> dict[str, list[str]]:
    """
    The statements that bind each name of ``body`` at module level, as text
    to compare: an assignment, a definition or an import in the module's
    scope or, under a ``global`` declaration, in a nested one. A function
    that only reads a name under such a declaration binds nothing. An
    assignment expression in a comprehension of the module's scope binds
    there too; since Python 3.12 that comprehension has no scope to ask, and
    ``symtable`` has the name as declared ``global`` in the module's scope
    alone.
    """
    bindings: dict[str, list[str]] = {}
    for stmt in ast.parse(body).body:
        text, future = _postponed(ast.unparse(stmt))
        module, *nested = _symbol_tables(text)
        walrus = {
            node.target.id for node in ast.walk(stmt) if isinstance(node, ast.NamedExpr)
        }
        bound: set[str] = set()
        for symbol in module.get_symbols():
            name = symbol.get_name()
            if (
                symbol.is_assigned()
                or symbol.is_imported()
                or (
                    symbol.is_declared_global()
                    and name in walrus
                    and not any(name in table.get_identifiers() for table in nested)
                )
            ):
                bound.add(name)
        for table in nested:
            for symbol in table.get_symbols():
                if symbol.is_declared_global() and (
                    symbol.is_assigned() or symbol.is_imported()
                ):
                    bound.add(symbol.get_name())
        bound.discard(future)
        for name in bound:
            bindings.setdefault(name, []).append(ast.dump(stmt))
    return bindings


class _ModuleNamePlaces:
    """
    Where the code of a module names its module-level name ``old``: the line
    and the byte column of each identifier that binds it or reads it.

    The syntax tree gives the identifiers and ``symtable`` says which variable
    one is: in a function that has a parameter or a variable of the spelling,
    the identifier is that one and stays. A scope of the tree has the symbol
    table of its name and line; several of one name on one line are taken in
    the order in which Python's own pass meets them, which visits a
    function's defaults and decorators, and a comprehension's first iterable,
    in the enclosing scope. A keyword argument, an attribute and the text of
    a string are no identifiers (including the label of an f-string's
    ``=`` specifier). An annotation is text in the
    file (``_postponed``) and is renamed for whoever evaluates it
    (``annotation``). The lines are those of ``_postponed``, one more than
    the module's.
    """

    def __init__(self, body: str, old: str) -> None:
        self.old = old
        self.text, _ = _postponed(body)
        self.lines = [line.encode() for line in self.text.split("\n")]
        self.places: set[tuple[int, int]] = set()
        self.taken: dict[tuple[int, str, int], int] = {}
        self.fstring: ast.JoinedStr | None = None
        self.fstring_reads: dict[ast.JoinedStr, list[ast.Name]] = {}
        self.class_fallbacks: dict[tuple[str, int], set[str]] | None = None
        # The first line of the text that the tables of the scopes count from.
        self.first_line = 1
        module = symtable.symtable(self.text, "<config>", "exec")
        for stmt in ast.parse(self.text).body:
            self.visit(stmt, module)

    def refuse(self, why: str) -> ValueError:
        return ValueError(
            f"standalone AOT file: cannot give a config its own {self.old!r}, "
            f"which the configs bind differently at module level: {why}"
        )

    def is_module_name(self, table: symtable.SymbolTable) -> bool:
        if table.get_type() == "module":
            return True
        return (
            self.old in table.get_identifiers() and table.lookup(self.old).is_global()
        )

    def scope(
        self, table: symtable.SymbolTable, name: str, lineno: int
    ) -> symtable.SymbolTable | None:
        key = (table.get_id(), name, lineno)
        tables = [
            child
            for child in table.get_children()
            if child.get_name() == name
            and child.get_lineno() == lineno - self.first_line + 1
        ]
        index = self.taken.get(key, 0)
        self.taken[key] = index + 1
        return tables[index] if index < len(tables) else None

    def function_scope(
        self, table: symtable.SymbolTable, name: str, lineno: int
    ) -> symtable.SymbolTable:
        scope = self.scope(table, name, lineno)
        if scope is None:
            raise self.refuse(f"the scope of {name!r} is not one that the pass follows")
        return scope

    def definition(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
        table: symtable.SymbolTable,
    ) -> None:
        """The name of a ``def`` or a ``class``, which binds it in the scope
        around the statement."""
        if node.name == self.old and self.is_module_name(table):
            keyword = re.match(
                rb"(?:async\s+)?(?:def|class)\s+",
                self.lines[node.lineno - 1][node.col_offset :],
            )
            assert keyword is not None
            self.place(node.lineno, node.col_offset + keyword.end())

    def annotation(self, node: ast.expr | None) -> None:
        """An annotation is text in the file. Whoever evaluates it
        (``inspect.signature`` with ``eval_str``, as CuTe DSL does for its
        functions, or ``typing.get_type_hints``) reads its names from the
        module, whatever scope the function is in: the annotation is a module
        of its own to ``symtable``, which knows the scopes inside it."""
        if isinstance(node, ast.Starred):
            node = node.value
        if node is None or not any(
            isinstance(inner, ast.Name) and inner.id == self.old
            for inner in ast.walk(node)
        ):
            return
        source = ast.get_source_segment(self.text, node)
        table = symtable.symtable(f"({source})", "<annotation>", "eval")
        # The walk of an annotation is on its own: its lines count from the
        # annotation's first, and its scopes are taken from the first on.
        outer = self.first_line, self.taken
        self.first_line, self.taken = node.lineno, {}
        self.visit(node, table)
        self.first_line, self.taken = outer

    def place(self, lineno: int, column: int) -> None:
        self.places.add((lineno, column))

    def visit_all(
        self, nodes: Iterable[ast.AST | None], table: symtable.SymbolTable
    ) -> None:
        for node in nodes:
            if node is not None:
                self.visit(node, table)

    def visit(self, node: ast.AST, table: symtable.SymbolTable) -> None:
        if isinstance(node, ast.Name):
            if node.id != self.old:
                return
            if table.get_type() != "module" and node.id not in table.get_identifiers():
                # Not a variable of the scope that the pass took the
                # identifier to be in.
                raise self.refuse(f"the pass cannot place line {node.lineno - 1}")
            if self.is_module_name(table):
                if self.fstring is not None:
                    # Preserve the literal parts while rewriting expressions.
                    # Older Python only places the full f-string reliably.
                    self.fstring_reads.setdefault(self.fstring, []).append(node)
                else:
                    self.place(node.lineno, node.col_offset)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.definition(node, table)
            arguments = node.args
            self.visit_all(
                [*arguments.defaults, *arguments.kw_defaults, *node.decorator_list],
                table,
            )
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                arguments.vararg,
                *arguments.kwonlyargs,
                arguments.kwarg,
            ):
                if argument is not None:
                    self.annotation(argument.annotation)
            self.annotation(node.returns)
            self.visit_all(
                node.body, self.function_scope(table, node.name, node.lineno)
            )
        elif isinstance(node, ast.ClassDef):
            self.definition(node, table)
            self.visit_all([*node.bases, *node.keywords, *node.decorator_list], table)
            inner = self.function_scope(table, node.name, node.lineno)
            # symtable can omit the read in += and inlined comprehensions.
            if (
                self.old in inner.get_identifiers()
                and inner.lookup(self.old).is_local()
            ):
                if self.class_fallbacks is None:
                    self.class_fallbacks = class_fallback_reads(self.text)
                first = min([node.lineno, *(dec.lineno for dec in node.decorator_list)])
                if self.old in self.class_fallbacks.get((node.name, first), ()):
                    raise self.refuse(
                        f"the class {node.name!r} has an attribute of that name"
                    )
            self.visit_all(node.body, inner)
        elif isinstance(node, ast.Lambda):
            self.visit_all([*node.args.defaults, *node.args.kw_defaults], table)
            self.visit(node.body, self.function_scope(table, "lambda", node.lineno))
        elif isinstance(
            node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
            first, *rest = node.generators
            self.visit(first.iter, table)
            # Since Python 3.12 a comprehension has no symbol table of its own.
            inner = self.scope(table, _COMPREHENSIONS[type(node)], node.lineno) or table
            self.visit_all([first.target, *first.ifs, *rest], inner)
            if isinstance(node, ast.DictComp):
                self.visit_all([node.key, node.value], inner)
            else:
                self.visit(node.elt, inner)
        elif isinstance(node, ast.AnnAssign):
            self.visit(node.target, table)
            class_local = (
                table.get_type() == "class"
                and self.old in table.get_identifiers()
                and table.lookup(self.old).is_local()
                and table.lookup(self.old).is_assigned()
            )
            if not class_local:
                self.annotation(node.annotation)
            self.visit_all([node.value], table)
        elif isinstance(node, ast.Global):
            if self.old in node.names:
                # The statement holds its names as text: the keyword, then
                # the names between commas, over the lines of the statement.
                assert node.end_lineno is not None
                assert node.end_col_offset is not None
                for lineno in range(node.lineno, node.end_lineno + 1):
                    line = self.lines[lineno - 1]
                    if lineno == node.end_lineno:
                        line = line[: node.end_col_offset]
                    start = node.col_offset if lineno == node.lineno else 0
                    row = line[start:].decode()
                    for match in re.finditer(r"[^\s,\\]+", row):
                        if match.group() == self.old:
                            column = start + len(row[: match.start()].encode())
                            self.place(lineno, column)
        elif isinstance(node, ast.JoinedStr):
            outer = self.fstring
            self.fstring = outer if outer is not None else node
            self.visit_all(ast.iter_child_nodes(node), table)
            self.fstring = outer
        else:
            self.visit_all(ast.iter_child_nodes(node), table)


_COMPREHENSIONS: dict[type, str] = {
    ast.ListComp: "listcomp",
    ast.SetComp: "setcomp",
    ast.DictComp: "dictcomp",
    ast.GeneratorExp: "genexpr",
}


def _rename_module_name(body: str, old: str, new: str) -> str:
    """
    Rename the module-level name ``old`` of ``body``, where the module binds
    it and where its code reads it (``_ModuleNamePlaces``).
    """
    finder = _ModuleNamePlaces(body, old)
    target = old.encode()
    source = finder.text.encode()
    line_offsets = [0]
    for line in finder.lines:
        line_offsets.append(line_offsets[-1] + len(line) + 1)
    edits: list[tuple[int, int, bytes]] = []
    for lineno, column in finder.places:
        start = line_offsets[lineno - 1] + column
        end = start + len(target)
        if source[start:end] != target:
            raise finder.refuse(f"line {lineno - 1} does not hold it as written")
        edits.append((start, end, new.encode()))
    for fstring, names in finder.fstring_reads.items():
        assert fstring.end_lineno is not None
        assert fstring.end_col_offset is not None
        start = line_offsets[fstring.lineno - 1] + fstring.col_offset
        end = line_offsets[fstring.end_lineno - 1] + fstring.end_col_offset
        for name in names:
            name.id = new
        edits.append((start, end, ast.unparse(fstring).encode()))
    chunks = []
    cursor = 0
    for start, end, replacement in sorted(edits):
        assert cursor <= start
        chunks.extend((source[cursor:start], replacement))
        cursor = end
    chunks.append(source[cursor:])
    renamed = b"".join(chunks).partition(b"\n")[2].decode()
    for table in _symbol_tables(_postponed(renamed)[0]):
        if old in table.get_identifiers() and (
            table.get_type() == "module" or table.lookup(old).is_global()
        ):
            # A binding that the syntax tree holds as text: an import, the
            # name of ``except ... as``, a capture of a ``match`` statement.
            raise finder.refuse("a statement binds it without an identifier")
    return renamed


def _separate_config_names(bodies: list[str], used: set[str]) -> list[str]:
    """
    Give each config its own name for what the configs bind differently.

    ``_rename_config_symbols`` covers the names that every module has. A
    module can bind more at module level: a CuTe module its inlined constants
    (``_BLOCK_SIZE_0 = 32``) and the modules of the device kernels of a
    split-K kernel (``_helion_split_k_native = PyCodeCache.load(...)``), a
    Triton module the loop helpers that a cross-loop pipeline outlines
    (``tile_dependency_root_0``). The code of a config reads such a name when
    it is compiled or called, and by then the binding of the file's last
    config stands for all of them. A name that several configs bind with
    statements that differ gets a name per config; one that they bind alike
    (shared user code, a combine function) is left alone.
    """
    bodies = list(bodies)
    while True:
        bindings = [_module_bindings(body) for body in bodies]
        forms: dict[str, set[tuple[str, ...]]] = {}
        for binding in bindings:
            for name, statements in binding.items():
                forms.setdefault(name, set()).add(tuple(statements))
        differing = sorted(name for name, seen in forms.items() if len(seen) > 1)
        if not differing:
            return bodies
        # Renaming one name changes the statements that read it, which can
        # make their own names differ: hence the loop.
        for name in differing:
            for index, binding in enumerate(bindings):
                if name in binding:
                    fresh = _fresh_name(f"{name}_c{index}", used)
                    bodies[index] = _rename_module_name(bodies[index], name, fresh)


def _referenced_globals(table: symtable.SymbolTable) -> set[str]:
    """Global reads, including those in nested functions and comprehensions."""
    names = {
        symbol.get_name()
        for symbol in table.get_symbols()
        if symbol.is_global() and symbol.is_referenced()
    }
    for child in table.get_children():
        names.update(_referenced_globals(child))
    return names


def _key_requires_helion(source: str) -> bool:
    tree = ast.parse(source)
    if imports_helion(tree):
        return True
    modules: set[str] = set()
    loaders = {"__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(
                a.asname or a.name for a in node.names if a.name == "importlib"
            )
        elif isinstance(node, ast.ImportFrom) and node.module == "importlib":
            loaders.update(
                a.asname or a.name for a in node.names if a.name == "import_module"
            )
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        fn = call.func
        if (isinstance(fn, ast.Name) and fn.id in loaders) or (
            isinstance(fn, ast.Attribute)
            and fn.attr == "import_module"
            and isinstance(fn.value, ast.Name)
            and fn.value.id in modules
        ):
            name = (
                call.args[0]
                if call.args
                else next((kw.value for kw in call.keywords if kw.arg == "name"), None)
            )
            if not (
                isinstance(name, ast.Constant)
                and isinstance(name.value, str)
                and name.value.partition(".")[0] not in ("", "helion")
            ):
                return True
    return False


def _standalone_heuristic_source(source: str, kernel_name: str) -> str:
    """Keep model initialization and the selector portable without a tuner dependency."""
    if not _key_requires_helion(source):
        return source
    tree = ast.parse(source)
    namespace_reads = {
        "globals",
        "locals",
        "vars",
        "exec",
        "eval",
        "__builtins__",
        "__import__",
    }
    # Compile mode discovers configs through this entry point. The exported file
    # dispatches with key_<kernel> instead. Keep defaults and annotations eager;
    # decorators or a reference from the remaining code can make the body live.
    tuner_name = f"autotune_{kernel_name}"
    tuners = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == tuner_name
    ]
    if len(tuners) == 1 and not tuners[0].decorator_list:
        tuner = tuners[0]
        original_body = tuner.body
        tuner.body = [ast.Pass()]
        rest = _referenced_globals(
            symtable.symtable(ast.unparse(tree), "<standalone selector>", "exec")
        )
        if tuner_name in rest or namespace_reads & rest:
            tuner.body = original_body
    used = _referenced_globals(
        symtable.symtable(ast.unparse(tree), "<standalone selector>", "exec")
    )
    # An indirect namespace lookup can observe even an otherwise unused import.
    if used & namespace_reads:
        raise ValueError("Standalone heuristic selector requires a Helion import")
    body = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            keep = []
            for alias in node.names:
                module = (
                    alias.name if isinstance(node, ast.Import) else node.module or ""
                )
                if module.split(".")[0] != "helion":
                    keep.append(alias)
                elif (
                    alias.name == "*"
                    or (alias.asname or alias.name.split(".")[0]) in used
                ):
                    raise ValueError(
                        "Standalone heuristic selector requires a Helion import"
                    )
            if not keep:
                continue
            node.names = keep
        body.append(node)
    tree.body = body
    portable_source = ast.unparse(tree)
    if _key_requires_helion(portable_source):
        raise ValueError("Standalone heuristic selector requires a Helion import")
    return portable_source


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def remove_stale_bytecode(path: Path) -> None:
    """Remove the bytecode the running interpreter keeps for the standalone
    file at ``path``, once a writer has replaced that file. Both writers
    call it.

    Python checks bytecode against the size of the source and its timestamp
    in whole seconds: after a rewrite of the same size within that second,
    an import would run the bytecode of the file replaced.
    """
    # Best effort: OSError covers a file that has no bytecode, the usual
    # case, and bytecode this process may not remove (a ``__pycache__``
    # another account wrote, a read-only bytecode directory). The file is
    # replaced by now, so the export must not fail over a cache file: it
    # goes on as it would without the removal, and in that corner the stale
    # import stays possible.
    with contextlib.suppress(OSError):
        Path(importlib.util.cache_from_source(path)).unlink()


def generate_standalone_file(
    kernel_name: str,
    triton_codes: list[str],
    heuristic_code: str,
    output_dir: Path,
    kernel_source_file: str | None = None,
    dispatch_keys: list[tuple[object, ...]] | None = None,
    tensor_descriptor_guards: bool = False,
    *,
    structural_policy: StructuralPolicy | None = None,
    user_key: Callable[..., object] | None = None,
    _key_source: tuple[str, str] | None = None,
    _variants_only: bool = False,
    dynamic_groups: list[tuple[tuple[object, ...], list[int]]] | None = None,
    index_limit: int | None = None,
    expected_width: int | None = None,
    use_strides: bool = True,
    specialized_input_facts: SpecializedInputFacts = (),
    runtime_guards: tuple[RuntimeGuard, ...] = (),
    runtime_guard_plans: tuple[tuple[RuntimeGuard, ...], ...] | None = None,
) -> Path:
    """
    Generate one standalone ``.py`` file containing every selected config.

    Backends with a dependency-free launcher produce Helion-free output. CuTe
    currently retains its Helion runtime launcher import.

    Each config's symbols get a ``_c<N>`` suffix to avoid collisions
    (``_rename_config_symbols``, ``_separate_config_names``). Static
    shape variants can provide ``dispatch_keys`` so the public function rejects
    uncompiled call signatures instead of applying a shape-incompatible config.

    Args:
        kernel_name: Name of the kernel function.
        triton_codes: Triton code strings, one per selected config.
        heuristic_code: Generated heuristic Python source.
        output_dir: Fallback directory when *kernel_source_file* is ``None``.
        kernel_source_file: When set, writes next to the source file.
        dispatch_keys: Optional static call keys parallel to *triton_codes*.
        tensor_descriptor_guards: At least one static variant uses tensor-descriptor
            runtime predicates. Try its more specific key before any plain key.
        use_strides: Include argument strides in an ordinary dynamic width
            guard when the device uses the input layout as given.
        expected_width: Bound index width class for a dynamic artifact with one
            compiled binding. Reject incompatible calls before invoking the child.
        specialized_input_facts: Binding-time literals and tensor metadata that an
            ordinary dynamic child substituted as constants.
        index_limit: Fixed index dtype maximum for dynamic exports;
            by default use automatic Int32/Int64 indexing.
        runtime_guards: Legacy single structural guard plan. Static keys are
            ``(call_key, guard_key)``; dynamic-group keys wrap that pair as
            ``("exact" | "dynamic", (call_key, guard_key))``.
        runtime_guard_plans: Structural plans carried by static keys as
            ``(plan, call_key, guard_key)`` and dynamic-group keys as
            ``("exact" | "dynamic", (plan, call_key, guard_key))``. Every key's
            plan must be listed. Do not combine explicit plans with nonempty
            ``runtime_guards``.

        _variants_only: Emit only the ordered private children so the artifact
            loader can dispatch after validating its full input contract.

    Returns:
        Path to the generated file.
    """
    if (
        user_key is not None
        and dispatch_keys is None
        and (structural_policy is not None or len(triton_codes) > 1)
    ):
        from .aot_structural_export import _user_key_source

        _key_source = _user_key_source(user_key)
    if structural_policy is not None:
        if expected_width is not None:
            raise ValueError(
                "Structural standalone widths are selected by dynamic_groups"
            )
        from .aot_structural_export import generate_policy_standalone

        return generate_policy_standalone(
            kernel_name,
            triton_codes,
            heuristic_code,
            output_dir,
            kernel_source_file,
            dispatch_keys,
            structural_policy,
            _key_source,
            dynamic_groups,
            runtime_guards,
            runtime_guard_plans,
            index_limit,
        )
    if dispatch_keys is not None:
        if len(dispatch_keys) != len(triton_codes):
            raise ValueError("dispatch_keys must match triton_codes")
        if len(set(dispatch_keys)) != len(dispatch_keys):
            raise ValueError("dispatch_keys must be unique")
        ordered = sorted(
            zip(dispatch_keys, triton_codes, strict=True),
            key=lambda item: repr(item[0]),
        )
        dispatch_keys = [key for key, _code in ordered]
        triton_codes = [code for _key, code in ordered]
    n = len(triton_codes)

    # -- collect imports & bodies -------------------------------------------
    all_imports: set[str] = set()
    bodies: list[str] = []
    needs_runtime = False
    runtime_source: str | None = None
    runtime_references: set[str] = set()
    has_helion_deps = False
    needs_helion_import = False

    backend_imports = [
        native
        for backend in list_backends()
        if (native := get_backend_class(backend).aot_runtime_imports())
    ]
    private_globals = kernel_name in vars(builtins)
    for code in triton_codes:
        imports, body = _split_imports_and_body(code)
        body, scoped = unscoped_kernel_body(body, kernel_name)
        private_globals |= scoped
        # A runtime-backed variant can retain its own device helpers. The
        # exact launcher import identifies the backend for this variant.
        native_variants = [
            variant for variant in backend_imports if variant[0] in imports
        ]
        runtime_launchers = {launcher for launcher, _, _ in native_variants}
        allowed_helpers = {
            helper
            for _, helpers, static_helpers in native_variants
            for helper in (
                *helpers,
                *(static_helpers if dispatch_keys is not None else ()),
            )
        }
        for imp in imports:
            if "helion" in imp and imports_helion(ast.parse(imp)):
                if imp == "import helion.language as hl":
                    # The generated module postpones annotations. Retain the
                    # usual refusal if hl is also read by executable code.
                    source = "from __future__ import annotations\n" + body
                    table = symtable.symtable(source, "<child>", "exec")
                    if "hl" not in _referenced_globals(table) and not any(
                        "hl" in names for names in class_fallback_reads(source).values()
                    ):
                        continue
                # A compiler-selected alternate helper alias gains underscores
                # when a source parameter already owns its preferred name.
                if (
                    imp in runtime_launchers
                    or imp in allowed_helpers
                    or (" as " in imp and imp.rstrip("_") in allowed_helpers)
                ):
                    all_imports.add(imp)
                    has_helion_deps = True
                    continue
                if not _is_supported_helion_import(imp):
                    raise ValueError(
                        f"unsupported Helion import in standalone AOT input: {imp!r}"
                    )
                if "default_launcher" in imp:
                    needs_runtime = True
                needs_helion_import = needs_helion_import or imp == "import helion"
                continue
            all_imports.add(imp)
        references = _runtime_references(body)
        if runtime_launchers:
            # This variant's helpers execute against the installed runtime.
            if missing := [
                name for name in sorted(references) if not hasattr(runtime, name)
            ]:
                raise ValueError(
                    "unsupported Helion runtime helper in standalone AOT input: "
                    + ", ".join(missing)
                )
            needs_helion_import = needs_helion_import or bool(references)
        else:
            needs_runtime = needs_runtime or bool(references)
        # If a hand-linked variant embeds Triton's runtime, every reference
        # in that file must also exist in the namespace its shim installs.
        runtime_references.update(references)
        bodies.append(body)
    # Every variant shares the file's imports and module-level names.
    used = _config_identifiers(bodies)
    used.add(kernel_name)
    imported = _module_level_names(ast.parse("\n".join(all_imports)))
    used.update(imported)
    private_globals |= kernel_name in imported
    bodies = [
        _rename_config_symbols(body, kernel_name, i, used, scoped=private_globals)
        for i, body in enumerate(bodies)
    ]
    if n > 1:
        bodies = _separate_config_names(bodies, used)
    if has_helion_deps and needs_helion_import:
        # A file that imports its launcher from Helion has the package: the
        # host code of its kernel may call it (``helion.cdiv``).
        all_imports.add("import helion")
    if dispatch_keys is not None:
        all_imports.add("import inspect")
        all_imports.add("import torch")

    if not has_helion_deps and host_functions_read(ast.parse("\n".join(bodies))):
        # The host code of a kernel may call functions of the package
        # (``helion.cdiv``). A file without the package gets them from the
        # shim's namespace, so it has the shim.
        needs_runtime = True
    if needs_runtime:
        launcher_info = TritonBackend().dependency_free_launcher_info
        if unknown := runtime_references.difference(
            dependency_free_runtime_names(launcher_info)
        ):
            raise ValueError(
                "unsupported Helion runtime helper in standalone AOT input: "
                f"{', '.join(sorted(unknown))}"
            )
        runtime_source = dependency_free_runtime_source(
            launcher_info, ast.parse("\n".join(bodies))
        )
        all_imports.add("import types")
    embedded = TritonBackend().embedded_helper_source("\n".join(bodies))
    if embedded:
        all_imports.add("import types")

    # -- assemble -----------------------------------------------------------
    parts: list[str] = [
        f"# Auto-generated standalone Triton kernel for '{kernel_name}'.",
        (
            "# Uses Helion's CuTe runtime launcher."
            if has_helion_deps
            else "# No Helion dependency required at runtime."
        ),
        "",
        "from __future__ import annotations\n",
    ]
    for imp in sorted(all_imports):
        if "from __future__" not in imp:
            parts.append(imp)
    parts.append("")

    if runtime_source is not None:
        parts.append(runtime_source)
    if embedded:
        parts.append(embedded)
    if dispatch_keys is not None:
        parts.extend(
            [
                textwrap.dedent(
                    inspect.getsource(tensor_descriptor_runtime_alignment_signature)
                ),
                textwrap.dedent(inspect.getsource(_standalone_value_key)),
                textwrap.dedent(inspect.getsource(_standalone_call_key)),
            ]
        )

    sep = "=" * 65
    for i, body in enumerate(bodies):
        parts.extend([f"\n# {sep}", f"# Config {i}", f"# {sep}\n", body])

    selector_name = "_helion_aot_select"
    while kernel_name.startswith(selector_name):
        selector_name += "_"
    if n > 1 and dispatch_keys is None and not _variants_only:
        # The selector is a separate Python module. Its imports and builtins
        # must not resolve against the publicly named kernel or its children.
        # Its text is compiled as the AOT cache compiles the heuristic it
        # selects from (``load_policy_module``): without the future
        # statements of the file that executes it, this one's ``annotations``
        # among them, under which a heuristic's annotations are kept as text.
        model_source = _standalone_heuristic_source(heuristic_code, kernel_name)
        key_name = f"key_{kernel_name}"
        parts.extend(
            [
                f"\n# {sep}",
                "# Heuristic dispatch",
                f"# {sep}\n",
                f"def {selector_name}():",
                "    from builtins import BaseException, compile, exec, globals",
                "    from hashlib import sha256",
                "    import os",
                "    from sys import modules",
                "    from types import ModuleType",
                f"    source = {model_source!r}",
                "    path = os.path.realpath(globals().get('__file__', __name__))",
                "    digest = sha256(os.fsencode(path) + b'\\x00' + source.encode()).hexdigest()",
                "    name = __name__ + '._helion_selector_' + digest",
                "    model = modules.get(name)",
                "    if model is None:",
                "        model = ModuleType(name)",
                "        model.__file__ = path",
                "        modules[name] = model",
                "        try:",
                "            exec(",
                "                compile(source, '<string>', 'exec', dont_inherit=True),",
                "                model.__dict__,",
                "            )",
                "        except BaseException:",
                "            del modules[name]",
                "            raise",
                f"    if {key_name!r} in model.__dict__:",
                f"        return model.__dict__[{key_name!r}]",
                "    return lambda *args: model._predict(model._extract_features(*args))",
                f"{selector_name} = {selector_name}()",
            ]
        )

    if dispatch_keys is not None:
        parts.extend([f"\n# {sep}", "# Static call dispatch", f"# {sep}\n"])
        parts.append("_STANDALONE_VARIANTS = {")
        for i, key in enumerate(dispatch_keys):
            parts.append(f"    {key!r}: _{kernel_name}_c{i},")
        parts.extend(
            [
                "}",
                f"_STANDALONE_SIGNATURE = inspect.signature(_{kernel_name}_c0)",
                "_STANDALONE_PARAMETER_NAMES = tuple(",
                "    name",
                "    for name, parameter in _STANDALONE_SIGNATURE.parameters.items()",
                "    if parameter.kind in (",
                "        inspect.Parameter.POSITIONAL_ONLY,",
                "        inspect.Parameter.POSITIONAL_OR_KEYWORD,",
                "    )",
                ")",
                f"\ndef {kernel_name}(*args, **kwargs):",
                "    bound = _STANDALONE_SIGNATURE.bind(*args, **kwargs)",
                "    bound.apply_defaults()",
                "    values = tuple(bound.arguments[name] for name in _STANDALONE_PARAMETER_NAMES)",
                f"    key = _standalone_call_key(values, tensor_descriptor_guards={tensor_descriptor_guards!r})",
                "    fn = _STANDALONE_VARIANTS.get(key)",
            ]
        )
        if tensor_descriptor_guards:
            # A binding that needs no descriptor predicates can share this
            # file. Report the original alignment in case both lookups miss.
            parts.extend(
                [
                    "    if fn is None:",
                    "        fn = _STANDALONE_VARIANTS.get(_standalone_call_key(values))",
                ]
            )
        parts.extend(
            [
                "    if fn is None:",
                '        raise ValueError(f"No standalone variant for call signature {key!r}")',
                "    return fn(*args, **kwargs)",
                "",
            ]
        )
    elif not _variants_only:
        select_expr = "0" if n == 1 else f"{selector_name}(*args)"
        guard_name = "_helion_aot_width_guard"
        while kernel_name.startswith(guard_name):
            guard_name += "_"
        if specialized_input_facts or expected_width is not None or n > 1:
            children = ", ".join(f"_{kernel_name}_c{i}" for i in range(n))
            parts.extend(
                [
                    f"def {guard_name}():",
                    "    from builtins import RuntimeError, ValueError, any, bool, getattr, int, isinstance, max, next, sum, tuple, type, zip",
                    "    import dataclasses",
                    "    import inspect",
                    "    import torch",
                    f"    signatures = tuple(inspect.signature(child) for child in ({children},))",
                    "    signature = next((sig for sig in signatures if not any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values())), signatures[0])",
                    "    names = tuple(name for name, p in signature.parameters.items() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD))",
                ]
            )
            if expected_width is not None:
                parts.extend(
                    [
                        textwrap.indent(inspect.getsource(_index_tensors), "    "),
                        textwrap.indent(inspect.getsource(_tensor_index_class), "    "),
                        textwrap.indent(
                            inspect.getsource(_dynamic_tensor_width_key), "    "
                        ),
                    ]
                )
            features = "normalized"
            if _key_source is not None:
                from .aot_kernel import _flatten_key_value

                key_source, key_name = _key_source
                if not has_helion_deps and _key_requires_helion(key_source):
                    from ..runtime.structural_policy import StructuralPolicyError

                    raise StructuralPolicyError(
                        "Dependency-free standalone user key requires a Helion import "
                        "or an unresolved dynamic import"
                    )
                features = "_flatten_key_value(user_key(*normalized))"
                # Keep captured globals in the key's own namespace. The public
                # kernel can itself be named like a builtin used by the flattener.
                parts.extend(
                    [
                        "    from builtins import exec, float, list, str",
                        "    key_globals = {}",
                        f"    exec({key_source!r}, key_globals)",
                        f"    user_key = key_globals[{key_name!r}]",
                        textwrap.indent(inspect.getsource(_flatten_key_value), "    "),
                    ]
                )
            if specialized_input_facts:
                from .aot_structural_export import _matches_specialized_input
                from .aot_structural_export import _project_input

                parts.extend(
                    [
                        "    from builtins import TypeError, dict, float, getattr, len, list, object, repr, sorted, str, type",
                        textwrap.indent(
                            inspect.getsource(_standalone_value_key), "    "
                        ),
                        textwrap.indent(inspect.getsource(_project_input), "    "),
                        textwrap.indent(
                            inspect.getsource(_matches_specialized_input), "    "
                        ),
                    ]
                )
            parts.extend(
                [
                    "    def check(args, kwargs):",
                    "        bound = signature.bind(*args, **kwargs)",
                    "        bound.apply_defaults()",
                ]
            )
            if expected_width is not None:
                parts.extend(
                    [
                        "        tensors = _index_tensors(tuple(bound.arguments.values()))",
                        f"        width = max((_dynamic_tensor_width_key(x, {index_limit!r}, use_strides={use_strides!r}) for x in tensors), default=0)",
                        f"        if width > {expected_width}:",
                        '            raise ValueError("No standalone variant for the requested index width")',
                    ]
                )
            if specialized_input_facts:
                parts.extend(
                    [
                        "        values = tuple(bound.arguments[name] for name in names)",
                        f"        if any(not _matches_specialized_input(values, path, value) for path, value in {specialized_input_facts!r}):",
                        '            raise ValueError("No standalone variant for the specialized input value")',
                    ]
                )
            parts.extend(
                [
                    "        normalized = tuple(bound.arguments[name] for name in names) if names else args",
                    f"        return {features}",
                    "    return check",
                    f"{guard_name} = {guard_name}()",
                ]
            )
        parts.append(f"\ndef {kernel_name}(*args, **kwargs):")
        if specialized_input_facts or expected_width is not None or n > 1:
            parts.append(f"    normalized = {guard_name}(args, kwargs)")
            select_expr = select_expr.replace("*args", "*normalized")
        parts.append("    return [")
        for i in range(n):
            parts.append(f"        _{kernel_name}_c{i},")
        parts.extend([f"    ][{select_expr}](*args, **kwargs)", ""])

    content = "\n".join(parts)
    tree = ast.parse(content)
    if not _variants_only and private_globals:
        content = ast.unparse(scope_kernel_globals(tree, kernel_name)) + "\n"
    else:
        _check_kernel_name_not_shadowed(tree, [], kernel_name)

    # -- write --------------------------------------------------------------
    if kernel_source_file is not None:
        source_path = Path(kernel_source_file)
        out_file = (
            source_path.parent / f"{source_path.stem}_{kernel_name}_standalone.py"
        )
    else:
        out_file = output_dir / f"{kernel_name}_standalone.py"

    out_file.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_file.parent,
            prefix=f".{out_file.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp:
            temp_path = Path(temp.name)
            temp.write(content)
        temp_path.replace(out_file)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    remove_stale_bytecode(out_file)
    log.info("Standalone file: %s", out_file)
    return out_file
