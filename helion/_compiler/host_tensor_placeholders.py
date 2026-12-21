"""The name that generated code prints for a tensor of the host that device code
uses without loading it, and the error that names that tensor.

Device code has no value for a tensor of the host until a load. A memory
operation addresses such a tensor through the host's name for it; a lowering
that prints the tensor as any other operand prints a placeholder that nothing
defines, ``_unloaded_host_tensor_<host name>``, allocated in the device
function's namespace. The backend's compiler then fails on it where, and only
where, it compiles that use, as it failed on ``main``'s bare ``_host_tensor``:
a side of an ``if`` that it does not compile fails nowhere.

The generated module records, for each placeholder that its code holds, the
tensor's host expression and a use of it (its first use that takes its value,
or, where only addressing prints it, its first use), under a key of its
globals that no name of Python code can take (``RECORD``). Each backend's
launcher hands its failure to ``raise_unloaded_host_tensor`` with the globals
of the kernel's own module, which raises ``HostTensorDirectUsage`` for the
compiler's diagnostic of an undefined placeholder. In a standalone module a
record names only tensors of that kernel; in an Inductor wrapper shared by
several templates, :func:`namespace_inductor_record` suffixes each template's
placeholders and merges their entries so every lookup still resolves to its
own template.
"""

from __future__ import annotations

import ast
import inspect
import re
from typing import TYPE_CHECKING
from typing import cast

from .. import exc

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from types import FunctionType

PREFIX = "_unloaded_host_tensor_"
#: The key of a generated module's globals: placeholder -> (host expression,
#: operation). It is no identifier, so no function or variable can take it.
RECORD = "<helion: unloaded host tensors>"

# The diagnostics of an undefined name, not the source lines that a compiler's
# error quotes around it (a side that it did not compile among them), nor a
# message that a user's assertion spells like one.
_NAME_ERROR_UNDEFINED = (
    # Python's NameError: the CuTe DSL, JAX and FlyDSL trace the kernel by
    # running it, and Triton's interpreter runs it.
    re.compile(rf"name '({PREFIX}\w*)' is not defined"),
    # Triton's own NameError, which its front end raises bare under
    # ``TRITON_FRONT_END_DEBUGGING=1``: the whole message.
    re.compile(rf"\A({PREFIX}\w*) is not defined\Z"),
)
_COMPILER_UNDEFINED = (
    # Triton's front end: the repr of the NameError that it raises from
    # (``CompilationError.error_message``).
    re.compile(rf"NameError\('({PREFIX}\w*) is not defined'\)"),
    # clang, which compiles Metal's MSL.
    re.compile(rf"undeclared identifier '({PREFIX}\w*)'"),
)


def record_statement(record: Mapping[str, tuple[str, str]]) -> ast.stmt:
    """``globals()[RECORD] = {placeholder: (host expression, operation)}``,
    built from AST nodes: a host expression may hold any character."""
    keys: list[ast.expr | None] = [ast.Constant(name) for name in record]
    values: list[ast.expr] = [
        ast.Tuple([ast.Constant(host), ast.Constant(operation)], ast.Load())
        for host, operation in record.values()
    ]
    target = ast.Subscript(
        ast.Call(ast.Name("globals", ast.Load()), [], []),
        ast.Constant(RECORD),
        ast.Store(),
    )
    return ast.fix_missing_locations(
        ast.Assign([target], ast.Dict(keys, values), lineno=0)
    )


def namespace_inductor_record(
    module: ast.Module, suffix: str, *, device_code_in_strings: bool
) -> None:
    """Give a template's diagnostic placeholders unique names in a shared wrapper."""
    for pos, stmt in enumerate(module.body):
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target = stmt.targets[0]
        if not (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Call)
            and isinstance(target.value.func, ast.Name)
            and target.value.func.id == "globals"
            and not target.value.args
            and not target.value.keywords
            and isinstance(target.slice, ast.Constant)
            and target.slice.value == RECORD
        ):
            continue
        if not isinstance(stmt.value, ast.Dict):
            continue
        names: dict[str, str] = {}
        keys: list[ast.expr | None] = []
        for key in stmt.value.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                renamed_key = f"{key.value}_{suffix}"
                names[key.value] = renamed_key
                keys.append(ast.Constant(renamed_key))
            else:
                keys.append(key)
        if names:
            tokens = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b")
            # The record follows device code and precedes the Python host
            # wrapper. Only device code owns diagnostic placeholders.
            for device_stmt in module.body[:pos]:
                for child in ast.walk(device_stmt):
                    if isinstance(child, ast.Name) and child.id in names:
                        child.id = names[child.id]
                    elif (
                        device_code_in_strings
                        and isinstance(child, ast.Constant)
                        and isinstance(child.value, str)
                    ):
                        child.value = tokens.sub(
                            lambda m, ns=names: ns[m[0]], child.value
                        )
        setdefault = ast.Call(
            ast.Attribute(
                ast.Call(ast.Name("globals", ast.Load()), [], []),
                "setdefault",
                ast.Load(),
            ),
            [ast.Constant(RECORD), ast.Dict([], [])],
            [],
        )
        update = ast.Expr(
            ast.Call(
                ast.Attribute(setdefault, "update", ast.Load()),
                [ast.Dict(keys, list(stmt.value.values))],
                [],
            )
        )
        module.body[pos] = ast.fix_missing_locations(ast.copy_location(update, stmt))
        return


def module_globals(function: object) -> Mapping[str, object]:
    """The globals of the generated module that defines ``function``, the
    kernel's own function past a DSL decorator's ``__wrapped__``. An object
    that is no function there raises: a launcher passes its kernel's."""
    unwrapped = inspect.unwrap(cast("Callable[..., object]", function))
    return cast("FunctionType", unwrapped).__globals__


def _chain(error: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        # ``raise ... from`` sets the cause and suppresses the context.
        if current.__cause__ is not None or current.__suppress_context__:
            current = current.__cause__
        else:
            current = current.__context__


def _diagnostic(error: BaseException) -> str:
    # A Triton ``CompilationError`` quotes the kernel's source around the
    # failing node; its diagnostic is ``error_message``.
    message = vars(error).get("error_message")
    return message if isinstance(message, str) else str(error)


def raise_unloaded_host_tensor(
    error: BaseException, kernel_globals: Callable[[], Mapping[str, object]]
) -> None:
    """Raise ``HostTensorDirectUsage`` from ``error``, a failure of a launch,
    when its diagnostic (or that of an error it was raised from) is the
    undefined name of a placeholder that the kernel's module records;
    ``kernel_globals`` gives that module's globals and is asked only then.
    Any other error is left to the caller.  Each link of the chain is read
    whole before its cause: Python's forms only of a ``NameError``."""
    names = [
        match.group(1)
        for link in _chain(error)
        for pattern in (
            _COMPILER_UNDEFINED
            + (_NAME_ERROR_UNDEFINED if isinstance(link, NameError) else ())
        )
        for match in pattern.finditer(_diagnostic(link))
    ]
    if not names:
        return
    record = kernel_globals().get(RECORD)
    if not isinstance(record, dict):
        return
    for name in names:
        if name in record:
            host_name, operation = record[name]
            raise exc.HostTensorDirectUsage(host_name, operation) from error
