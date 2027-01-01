from __future__ import annotations

import ast
import enum
import functools
import linecache
import os
import re
import textwrap
import threading
import typing
from typing import TYPE_CHECKING
from typing import TypeVar

from .. import exc
from .output_lines import OutputLines
from .source_location import SourceLocation
from .source_location import SyntheticLocation
from .source_location import UnknownLocation
from .source_location import current_location

if TYPE_CHECKING:
    from collections.abc import Container
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence
    import types

    from .type_info import TypeInfo

    _T = TypeVar("_T", bound=ast.AST)
    _R = TypeVar("_R")

    class _TLS(typing.Protocol):
        active_nodes: list[ExtendedAST]


tls: _TLS = typing.cast("_TLS", threading.local())


def checked_call_keyword(name: object, earlier: Container[str]) -> str:
    if not isinstance(name, str):
        raise exc.TypeInferenceError("keywords must be strings")
    if name in earlier:
        raise exc.TypeInferenceError(f"multiple values for keyword argument {name!r}")
    return name


class LoopType(enum.Enum):
    UNSET = enum.auto()
    HOST = enum.auto()
    GRID = enum.auto()
    DEVICE = enum.auto()


class ExtendedAST:
    """
    We add some extra functionality to the AST classes, by dynamically
    subclassing each AST node class and mixing in this one.
    """

    _fields: tuple[str, ...]
    # A callable's TypeInfo can be shared by calls with different operands.
    # Keep this observation on the expression, including across AST rewrites.
    _observes_host_tensors: bool = False
    # A helper can return a literal after testing a symbolic offset.
    # Type propagation consumes this at the enclosing loop bound.
    _reads_storage_offset: bool = False
    # A static iteration has its own expression types and subscript rewrites,
    # but a declaration still belongs to its one source site.
    _static_source: ExtendedAST | None = None
    _static_steps: list[ast.AST] | None = None
    # A counted while whose initial value became known during typing.
    _counted_while_trips: int | None = None
    # A known start pending the receiver types of calls in the loop.
    _counter_start: tuple[int, frozenset[str]] | None = None
    # A scalar tensor whose aliases can change a counted while's start.
    _aliased_counter: bool = False
    _host_iteration: bool = False
    # A skipped declaration can reserve a config position before a live
    # static step supplies its concrete bounds.
    _reserved_block_id: int | None = None
    # AugAssign to a tensor referenced by the current static iterable.
    _updates_static_element: bool = False
    # Outer tensors updated in place through an iteration target.
    _iteration_updates: dict[str, None] | None = None

    def __init__(
        self,
        *,
        _location: SourceLocation,
        _type_info: TypeInfo | None = None,
        _loop_type: LoopType = LoopType.UNSET,
        _is_kernel_call: bool = False,
        _root_id: int | None = None,
        _compiler_inserted: bool = False,
        _plan: object = None,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self._type_info: TypeInfo | None = _type_info
        self._location: SourceLocation = _location
        self._loop_type: LoopType = _loop_type
        self._is_kernel_call: bool = _is_kernel_call
        self._root_id: int | None = _root_id
        # Set on host statements a backend rewrite added (not user source);
        # user-facing warnings about host tensor operations skip them.
        self._compiler_inserted: bool = _compiler_inserted
        # A backend's analysis result for the code this node emits (the gluon
        # backend's ``dot_input`` on a load, or a snippet-owned helper call
        # on Triton and TileIR). Kept through copies and clones.
        self._plan: object = _plan

    def new(self, fields: dict[str, object]) -> ExtendedAST:
        result = self.__class__(
            **fields,
            _location=self._location,
            _type_info=self._type_info,
            _loop_type=self._loop_type,
            _is_kernel_call=self._is_kernel_call,
            _root_id=self._root_id,
            _compiler_inserted=self._compiler_inserted,
            _plan=self._plan,
        )
        if self._observes_host_tensors:
            result._observes_host_tensors = True
        if self._aliased_counter:
            result._aliased_counter = True
        if self._counter_start is not None:
            result._counter_start = self._counter_start
        return self._location.to_ast(result)

    def fields(self) -> dict[str, object]:
        return {field: getattr(self, field) for field in self._fields}

    def copy(self, **changes: object) -> ExtendedAST:
        return self.new({**self.fields(), **changes})

    def __repr__(self) -> str:
        assert isinstance(self, ast.AST)
        return ast.dump(self)

    def update_type_info(self, type_info: TypeInfo) -> TypeInfo:
        if self._type_info is not None and type_info != self._type_info:
            type_info = self._type_info.merge(type_info)
        self._type_info = type_info
        return self._type_info

    def debug_annotations(self, *, origins: bool) -> list[str]:
        result = []
        if self._type_info:
            result.extend(self._type_info.debug_annotations(origins=origins))
        if self._loop_type != LoopType.UNSET:
            result.append(f"loop_type={self._loop_type.name}")
        return result

    def __enter__(self) -> None:
        try:
            tls.active_nodes.append(self)
        except AttributeError:
            tls.active_nodes = [self]
        self._location.__enter__()

    def __exit__(self, *args: object) -> None:
        self._location.__exit__(*args)
        tls.active_nodes.pop()

    @staticmethod
    def current() -> Sequence[ExtendedAST]:
        """Stack of nodes currently being processed."""
        try:
            return tls.active_nodes
        except AttributeError:
            tls.active_nodes = rv = []
            return rv


_to_extended: dict[type[ast.AST], type[ast.AST]] = {}


def get_wrapper_cls(cls: type[ast.AST]) -> type[ast.AST]:
    if new_cls := _to_extended.get(cls):
        return new_cls

    class Wrapper(ExtendedAST, cls):
        pass

    Wrapper.__name__ = cls.__name__
    rv = typing.cast("type[ast.AST]", Wrapper)
    _to_extended[cls] = rv
    return rv


def clone_ast(value: object) -> object:
    """Deep-copy Python/ExtendedAST nodes without dropping Helion source metadata."""
    if isinstance(value, list):
        return [clone_ast(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_ast(item) for item in value)
    if isinstance(value, ast.AST):
        fields = {field: clone_ast(getattr(value, field)) for field in value._fields}
        if isinstance(value, ExtendedAST):
            return value.copy(**fields)
        return ast.copy_location(type(value)(**fields), value)
    return value


# In source order: a try statement's handlers and else come before its finally.
_STATEMENT_LIST_FIELDS = ("body", "handlers", "orelse", "finalbody", "cases")


def iter_statements(body: Iterable[ast.AST]) -> Iterator[ast.stmt]:
    """Yield every statement of ``body`` and of the blocks nested in it.

    A statement-only walk: the expressions of each statement are skipped, so
    a pass whose trigger is a statement shape (a lane loop, an assignment) can
    scan a kernel body for it at a fraction of ``ast.walk``'s cost.
    """
    for stmt in body:
        if isinstance(stmt, ast.stmt):
            yield stmt
        for field in _STATEMENT_LIST_FIELDS:
            child = getattr(stmt, field, None)
            if isinstance(child, list):
                yield from iter_statements(child)


def create(cls: type[_T], **fields: object) -> _T:
    # pyrefly: ignore [unexpected-keyword]
    result = get_wrapper_cls(cls)(**fields, _location=current_location())
    assert isinstance(result, ExtendedAST)
    result._location.to_ast(result)
    return typing.cast("_T", result)


def create_arg(name: str, annotation: str | None = None) -> ast.arg:
    return create(
        ast.arg,
        arg=name,
        annotation=expr_from_string(annotation) if annotation else None,
        type_comment=None,
    )


def create_arguments(args: list[ast.arg]) -> ast.arguments:
    return create(
        ast.arguments,
        args=args,
        posonlyargs=[],
        defaults=[],
        kw_defaults=[],
        kwonlyargs=[],
    )


@functools.lru_cache(maxsize=512)
def _parse_statement(template: str) -> ast.stmt:
    # Substitution rebuilds this raw tree with fresh nodes and source locations.
    (statement,) = ast.parse(template).body
    return statement


def statement_from_string(template: str, **placeholders: ast.AST) -> ast.stmt:
    """
    Create an AST statement from a template string with placeholders.

    Uses {placeholder} syntax to mark placeholders that should be replaced with AST nodes.
    This supports two common patterns:

    1. Regular strings - placeholders use single braces:
        expr_from_string("tl.load({ptr} + {offset}, {mask})",
                        ptr=ptr_ast, offset=offset_ast, mask=mask_ast)

    2. f-strings - placeholders use double braces (which become single braces):
        name = "my_tensor"
        expr_from_string(f"tl.load({name} + {{offset}}, {{mask}})",
                        offset=offset_ast, mask=mask_ast)
        # In the f-string, {name} is interpolated to "my_tensor",
        # while {{offset}} becomes {offset} for placeholder replacement

    A placeholder alone on a line may be an ``ast.stmt``, which is substituted
    as that statement (an indented ``{store}`` line under ``if mask:``); a
    statement anywhere else fails an assertion.
    """
    location: SourceLocation = current_location()

    # Find all placeholders and validate
    pattern = r"\{(\w+)\}(?!:)"  # {word} not followed by colon (avoid dict keys)
    used = set(re.findall(pattern, template))
    if missing := used - placeholders.keys():
        raise KeyError(f"Missing placeholders: {sorted(missing)}")

    # Replace placeholders with unique identifiers to avoid naming conflicts
    # For example, "{x}" in "x = {x}" must not conflict with the variable "x"
    mapping = {}

    def make_unique(m: re.Match[str]) -> str:
        # Extract placeholder name from the regex match (e.g., "offset" from "{offset}")
        name = m.group(1)
        # Create a unique identifier that can't exist in user code
        # Using double underscores and "placeholder" to ensure uniqueness
        uid = f"__placeholder_{len(mapping)}__"
        # Store the mapping from unique ID to the actual AST node
        mapping[uid] = placeholders[name]
        return uid

    # First pass: Replace all {placeholder} with __placeholder_N__ in the template
    # This prevents conflicts and allows ast.parse to create a valid AST
    modified_template = re.sub(pattern, make_unique, template)

    # Parse the modified template into an AST
    statement = _parse_statement(modified_template)

    # Second pass: Recursively walk the AST and replace __placeholder_N__ identifiers
    # with the actual AST nodes provided by the user
    def _replace(node: _R) -> _R:
        # Handle lists by recursively transforming each element
        if isinstance(node, list):
            # pyrefly: ignore [bad-return]
            return [_replace(item) for item in node]

        # Pass through non-AST nodes unchanged (e.g., strings, numbers)
        if not isinstance(node, ast.AST):
            return node

        # A statement placeholder on a line of its own is that statement:
        # the line's ``Expr`` around it would render the statement after a
        # blank line, and the passes that match the statement would miss
        # ``Expr(value=<statement>)``.
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Name)
            and isinstance(mapping.get(node.value.id), ast.stmt)
        ):
            return mapping[node.value.id]

        # Replace placeholder names with their corresponding AST nodes
        if isinstance(node, ast.Name) and node.id in mapping:
            assert not isinstance(mapping[node.id], ast.stmt), (
                f"statement placeholder in an expression: {template!r}"
            )
            return mapping[node.id]

        # Recursively transform all child nodes and wrap in ExtendedAST subclass
        cls = get_wrapper_cls(type(node))
        # pyrefly: ignore [bad-return]
        return location.to_ast(
            cls(
                **{field: _replace(getattr(node, field)) for field in node._fields},
                # pyrefly: ignore [unexpected-keyword]
                _location=location,
            )
        )

    # Apply the second pass transformation to replace all placeholders
    return _replace(statement)


def expr_from_string(template: str, **placeholders: ast.AST) -> ast.AST:
    expr = statement_from_string(template, **placeholders)
    assert isinstance(expr, ast.Expr)
    return expr.value


def convert(
    node: ast.AST,
    code: types.CodeType | None = None,
    column_offset: int = 0,
) -> ast.AST:
    """Convert a standard AST tree into ExtendedAST with source locations.

    When ``code`` and ``column_offset`` are provided (e.g. from
    KernelCompiler.parse), nodes are mapped to real source locations via
    SourceLocation.from_ast.  When omitted (e.g. for inline Triton
    snippets parsed from string literals), nodes receive the ambient
    current_location instead.
    """
    if isinstance(node, ast.AST):
        cls = get_wrapper_cls(type(node))
        if "lineno" in node._attributes and code is not None:
            location = SourceLocation.from_ast(node, code, column_offset)
        else:
            location = current_location()
        with location:
            return cls(
                **{
                    field: convert(getattr(node, field), code, column_offset)
                    for field in node._fields
                },
                **{attr: getattr(node, attr) for attr in node._attributes},
                # pyrefly: ignore [unexpected-keyword]
                _location=location,
            )
    elif isinstance(node, list):
        # pyrefly: ignore [bad-return]
        return [convert(item, code, column_offset) for item in node]
    else:
        return node


class NodeVisitor(ast.NodeVisitor):
    def visit(self, node: ast.AST) -> ast.AST:
        assert isinstance(node, ExtendedAST)
        with node:
            try:
                visitor = getattr(
                    self,
                    f"visit_{node.__class__.__name__}",
                    self.generic_visit,
                )
                return visitor(node)
            except exc.Base:
                raise
            except Exception as e:
                raise exc.InternalError(e) from e


# Determine whether vanilla ast.unparse keeps parentheses in "(a, b) = c".
# If so, remove the parentheses via `_TupleParensRemovedUnparser` below.
# NOTE: this is to make Python source format consistent between Python 3.10 and 3.12+
_test_src: str = "(a, b) = c"
_needs_to_remove_tuple_parens: bool = (
    ast.unparse(ast.parse(_test_src)).lstrip().startswith("(")
)


class _TupleParensRemovedUnparser(
    # pyrefly: ignore [missing-attribute]
    ast._Unparser
):
    def visit_Tuple(self, node: ast.Tuple) -> None:
        if _needs_to_remove_tuple_parens and isinstance(
            getattr(node, "ctx", None), ast.Store
        ):
            if len(node.elts) == 1:  # single-element tuple
                # pyrefly: ignore [missing-attribute]
                self.traverse(node.elts[0])
                # pyrefly: ignore [missing-attribute]
                self.write(",")
            else:  # multi-element tuple
                # pyrefly: ignore [missing-attribute]
                self.interleave(lambda: self.write(", "), self.traverse, node.elts)
            return
        # For everything else fall back to default behavior
        super().visit_Tuple(node)


class _LocationAnnotatingOutputLines(OutputLines):
    # pyrefly: ignore [missing-attribute]
    def __init__(self, parent: ast._Unparser) -> None:
        super().__init__(parent)
        self._cache: dict[tuple[str, int, int], tuple[str, ...]] = {}
        self._last_location_key: tuple[str, int, int] | None = None

    def reset_last_location(self) -> None:
        super().reset_last_location()
        self._last_location_key = None

    def insert_location_comment(self, location: object) -> None:
        if isinstance(location, SyntheticLocation):
            return
        if not isinstance(location, (SourceLocation, UnknownLocation)):
            location = UnknownLocation()
        key = self._location_key(location)
        if key is None or key == self._last_location_key:
            return

        comments = self._comments_for_key(key, location)
        if comments:
            self.insert_comments(comments)
            self._last_location_key = key

    def _location_key(
        self, location: SourceLocation | UnknownLocation
    ) -> tuple[str, int, int] | None:
        if not location:
            return ("<unknown>", 0, 0)
        filename = location.filename
        if not filename:
            return None
        start = location.lineno or 0
        end = location.end_lineno or start
        return (filename, start, end)

    def _comments_for_key(
        self,
        key: tuple[str, int, int],
        location: SourceLocation | UnknownLocation,
    ) -> tuple[str, ...]:
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        filename, start, end = key
        if not location:
            comments = ("# src[unknown]: [source unavailable]",)
        elif start <= 0:
            comments = (
                f"# src[{os.path.basename(filename)}:{start}]: [source unavailable]",
            )
        else:
            lines = linecache.getlines(filename)
            if not lines:
                linecache.checkcache(filename)
                lines = linecache.getlines(filename)

            if not lines:
                comments = (
                    f"# src[{os.path.basename(filename)}:{start}]: [source unavailable]",
                )
            else:
                snippet_full = lines[start - 1 : end]
                if not snippet_full:
                    comments = (
                        f"# src[{os.path.basename(filename)}:{start}]: [source unavailable]",
                    )
                else:
                    max_lines = 3
                    truncated = len(snippet_full) > max_lines
                    snippet = snippet_full[:max_lines]
                    dedented = textwrap.dedent("".join(snippet))
                    body_list: list[str] = []
                    base_name = os.path.basename(filename)
                    for offset, dedented_line in enumerate(dedented.splitlines()):
                        stripped = dedented_line.rstrip()
                        if not stripped.strip():
                            continue
                        lineno = start + offset
                        body_list.append(f"# src[{base_name}:{lineno}]: {stripped}")
                    if truncated:
                        range_part = f"{start}-{end}" if end != start else f"{start}"
                        body_list.append(f"# src[{base_name}:{range_part}]: ...")
                    comments = (
                        tuple(body_list)
                        if body_list
                        else (f"# src[{base_name}:{start}]: [source unavailable]",)
                    )

        self._cache[key] = comments
        return comments


class _HelionUnparser(_TupleParensRemovedUnparser):
    _indent: int

    def __init__(
        self, *args: object, output_origin_lines: bool = True, **kwargs: object
    ) -> None:
        super().__init__(*args, **kwargs)
        if output_origin_lines:
            self.output = _LocationAnnotatingOutputLines(self)
        else:
            # pyrefly: ignore [bad-assignment]
            self.output = OutputLines(self)
        self._source = self.output
        self._output_origin_lines = output_origin_lines

    def visit(self, node: ast.AST) -> str:  # type: ignore[override]
        self.output.lines.clear()
        self.output.last_newline = 0
        self.output.reset_last_location()
        self.traverse(node)
        return "".join(self.output)

    def maybe_newline(self) -> None:  # type: ignore[override]
        output = getattr(self, "output", None)
        if output is not None and getattr(output, "_skip_next_newline", False):
            output._skip_next_newline = False
            return
        super().maybe_newline()

    def traverse(self, node: ast.AST | list[ast.AST]) -> None:
        if (
            self._output_origin_lines
            and isinstance(node, ExtendedAST)
            and isinstance(node, ast.stmt)
        ):
            if not isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.Import,
                    ast.ImportFrom,
                ),
            ):
                self.output.insert_location_comment(node._location)
        super().traverse(node)


def unparse(ast_obj: ast.AST, *, output_origin_lines: bool = True) -> str:
    unparser = _HelionUnparser(output_origin_lines=output_origin_lines)
    result = unparser.visit(ast_obj)
    del unparser.output  # break reference cycle
    return result
