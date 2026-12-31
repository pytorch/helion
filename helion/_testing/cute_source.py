"""Source-visible functions for fixtures that transform a shared Helion kernel."""

from __future__ import annotations

import ast
import inspect
import linecache
from typing import TYPE_CHECKING
from typing import Any
from typing import TypeVar

import helion

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import Kernel


_ReturnT = TypeVar("_ReturnT")


def function_from_ast(
    function: ast.FunctionDef,
    namespace: dict[str, Any],
    filename: str,
    *,
    copy_namespace: bool = True,
) -> Callable[..., Any]:
    """Compile a fixture while retaining source for normal Helion tracing."""
    source = ast.unparse(function) + "\n"
    linecache.cache[filename] = (
        len(source),
        None,
        source.splitlines(keepends=True),
        filename,
    )
    if copy_namespace:
        namespace = dict(namespace)
    exec(compile(source, filename, "exec"), namespace)
    return namespace[function.name]


def transform_kernel(
    kernel: Kernel[_ReturnT],
    transform: ast.NodeTransformer,
    *,
    name: str,
    filename: str,
    namespace: dict[str, Any] | None = None,
    static_shapes: bool = True,
    fast_math: bool | None = None,
) -> Kernel[_ReturnT]:
    """Rebuild a source-visible CuTe fixture from a shared kernel's AST.

    The caller retains its transform-specific rewrite-count assertions.
    An explicit namespace is used directly, so a real module's globals can
    retain importable helper origins. The default copies the source globals.
    ``static_shapes`` and ``fast_math`` are the rebuilt kernel's settings;
    ``fast_math`` is left to its default unless given (a plan that only
    takes a kernel under that policy needs it).
    """
    function = ast.parse(inspect.getsource(kernel.fn)).body[0]
    assert isinstance(function, ast.FunctionDef)
    function.decorator_list = []
    function.name = name
    transformed = transform.visit(function)
    assert isinstance(transformed, ast.FunctionDef)
    rebuilt = function_from_ast(
        transformed,
        kernel.fn.__globals__ if namespace is None else namespace,
        filename,
        copy_namespace=namespace is None,
    )
    if fast_math is None:
        return helion.kernel(rebuilt, backend="cute", static_shapes=static_shapes)
    return helion.kernel(
        rebuilt, backend="cute", static_shapes=static_shapes, fast_math=fast_math
    )


class _ExpandedTerms(ast.NodeVisitor):
    """The terms of all guards once the DSL has expanded them: what stands left of an
    ``and`` or ``or`` is there four times."""

    def __init__(self) -> None:
        self.count = 0

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        self.count += self.terms(node)

    def terms(self, node: ast.expr) -> int:
        if not isinstance(node, ast.BoolOp):
            return 1
        total = self.terms(node.values[0])
        for value in node.values[1:]:
            total = 4 * total + self.terms(value)
        return total


def expanded_guard_terms(code: str) -> int:
    """What DSL 4.8 makes of the guards of ``code`` (``boolean_guards``)."""
    counter = _ExpandedTerms()
    counter.visit(ast.parse(code))
    return counter.count
