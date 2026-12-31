"""Evaluate the sine and the cosine of one value together.

``torch.sin(x)`` and ``torch.cos(x)`` lower to ``cute.math.sin(x)`` and
``cute.math.cos(x)``.  Each reduces ``x`` to a quadrant, with a slow path for large
arguments, and evaluates one of the two polynomials or the other.
``cute.math.sincos(x)`` reduces ``x`` once, evaluates both and returns the bits of the
two calls.  Rotary embeddings, Fourier twiddles and Box-Muller normals take the sine
and the cosine of every angle.

``x`` may also be the register tensor of a matrix tile, whose ``cute.math.sincos`` the
NVVM backend does not compile.  The type tells the two apart, so the rewritten
statement chooses by it while CuTe traces the kernel, and traces one side alone.  It
asks ``cutlass.Numeric`` itself, because a kernel may be named ``isinstance``.

Two calls are shared when they are the values of plain assignments in one statement
list and take the same value with the same options.  The value is what the argument
holds there, so two names that were cast from one name are the same value: the sine
and the cosine of an fp16 value each cast it to fp32.  The pair is evaluated where the
first call was, which moves the second one up.  Between the two, no statement may
read or write the name that the second assigns, or leave the list.
"""

from __future__ import annotations

import ast
from itertools import starmap
from typing import NamedTuple

from ..ast_extension import statement_from_string
from ..ast_read_writes import binding_names
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import name_assignment
from ._ast_pass_utils import names_read
from ._ast_pass_utils import statement_lists

_CALLS = {"cute.math.sin": 0, "cute.math.cos": 1}
_CASTS = frozenset({"cutlass.Float16", "cutlass.BFloat16", "cutlass.Float32"})
_EXITS = (ast.Break, ast.Continue, ast.Return, ast.Raise)


class _Half(NamedTuple):
    """A statement ``name = cute.math.sin(x)``, or the cosine."""

    index: int
    part: int
    name: str
    call: ast.Call


class _Values:
    """The value that each name holds after the statements read so far."""

    def __init__(self) -> None:
        self.held: dict[str, object] = {}

    def of(self, node: ast.expr) -> object | None:
        """Equal for two expressions of one value; None where that is unknown."""
        if isinstance(node, ast.Name):
            return self.held.setdefault(node.id, (node.id, -1))
        if isinstance(node, ast.Constant):
            return type(node.value), repr(node.value)
        if (
            isinstance(node, ast.Call)
            and (cast := call_path_str(node.func)) in _CASTS
            and len(node.args) == 1
            and not node.keywords
            and (value := self.of(node.args[0])) is not None
        ):
            return cast, value
        return None

    def run(self, index: int, statement: ast.stmt) -> None:
        assigned = name_assignment(statement)
        value = None if assigned is None else self.of(assigned[1])
        for name in binding_names(statement):
            self.held[name] = (name, index)
        if assigned is not None and value is not None:
            self.held[assigned[0]] = value


def _half(index: int, statement: ast.stmt) -> _Half | None:
    if (
        (assigned := name_assignment(statement)) is not None
        and isinstance(call := assigned[1], ast.Call)
        and (part := _CALLS.get(call_path_str(call.func) or "")) is not None
        and len(call.args) == 1
        and all(
            option.arg == "fastmath" and isinstance(option.value, ast.Constant)
            for option in call.keywords
        )
    ):
        return _Half(index, part, assigned[0], call)
    return None


def _moves_up(half: _Half, between: list[ast.stmt]) -> bool:
    """Whether the name that ``half`` assigns may get its value before ``between``."""
    return not any(
        half.name in names_read(statement)
        or half.name in binding_names(statement)
        or any(isinstance(node, _EXITS) for node in ast.walk(statement))
        for statement in between
    )


def _shared(first: _Half, second: _Half) -> ast.stmt:
    """The statement that takes the place of ``first``."""
    sine, cosine = sorted((first, second), key=lambda half: half.part)
    value = ast.unparse(first.call.args[0])
    options = "".join(f", {ast.unparse(option)}" for option in first.call.keywords)
    return statement_from_string(
        f"{sine.name}, {cosine.name} = cute.math.sincos({value}{options}) "
        f"if cutlass.Numeric.__instancecheck__({value}) else "
        f"(cute.math.sin({value}{options}), cute.math.cos({value}{options}))"
    )


def _pairs(statements: list[ast.stmt]) -> list[tuple[_Half, _Half]]:
    """The calls to share in one statement list, the earlier of a pair first."""
    found = []
    halves = list(starmap(_half, enumerate(statements)))
    if len(halves) - halves.count(None) < 2:
        return found
    values = _Values()
    # The last call of each value that no call of the other function followed.
    waiting: dict[object, _Half] = {}
    for index, (statement, half) in enumerate(zip(statements, halves, strict=True)):
        value = None if half is None else values.of(half.call.args[0])
        if half is not None and value is not None:
            key = value, tuple(ast.unparse(option) for option in half.call.keywords)
            first = waiting.pop(key, None)
            if (
                first is not None
                and first.part != half.part
                and first.name != half.name
                and _moves_up(half, statements[first.index + 1 : index])
            ):
                found.append((first, half))
            else:
                waiting[key] = half
        values.run(index, statement)
    return found


def share_sincos(body: list[ast.stmt]) -> None:
    """Rewrite the statement lists of a finished kernel body in place."""
    for statements in statement_lists(body):
        pairs = _pairs(statements)
        for first, second in pairs:
            statements[first.index] = ast.fix_missing_locations(
                ast.copy_location(_shared(first, second), statements[first.index])
            )
        for _, second in reversed(pairs):
            del statements[second.index]
