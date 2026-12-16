"""A scalar subscript entry that can be negative, in the MMA-DAG lowering.

A Python int in a subscript counts from the end of its dim.  The lowering
places a tile by the entry itself (a base address, a TMA coordinate), so the
tests evaluate those places of the generated code at the entry's value: the
thread models do not run the lowering's tensor-memory code.
"""

from __future__ import annotations

import ast
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import sympy
import torch

import helion
from helion._compiler.cute.cute_mma_dag import Subscript
from helion._compiler.cute.cute_mma_dag import match_mma_dag
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_mma_dag_scalar_entries import EDGE
from helion._testing.cute_mma_dag_scalar_entries import PLANES
from helion._testing.cute_mma_dag_scalar_entries import grid_entry
from helion._testing.cute_mma_dag_scalar_entries import host_entry
from helion._testing.cute_mma_dag_scalar_entries import int_entry
from helion._testing.cute_mma_dag_scalar_entries import literal_entry
from helion._testing.cute_mma_dag_scalar_entries import operands
from helion._testing.cute_mma_dag_scalar_entries import reversed_entry
from helion._testing.cute_mma_dag_scalar_entries import stored_entry
from helion._testing.cute_mma_dag_scalar_entries import table_entry

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only

_PLANE_BYTES = EDGE * EDGE * 2
_FAR = 1_000_000


def _arguments(name: str) -> tuple[object, ...]:
    x, y = operands()
    if name == "table":
        return x, y, torch.empty((PLANES,), dtype=torch.int64), 0
    if name == "stored":
        return x[:3], x[:3], torch.empty_like(x), 0
    return (x, y, *{"literal": (), "reversed": (), "grid": (0, 1)}.get(name, (0,)))


# name: the kernel, the tensor the entry indexes, the bytes of one step of the
# entry's dim, and the names of the generated code that hold the entry's value
# (``md_i`` is a grid loop's value there).
_KERNELS: dict[str, tuple[Callable[..., torch.Tensor], str, int, Callable]] = {
    "int": (int_entry, "x", _PLANE_BYTES, lambda value: {"i": value}),
    "host": (host_entry, "x", _PLANE_BYTES, lambda value: {"i": value + 1}),
    "grid": (
        grid_entry,
        "x",
        _PLANE_BYTES,
        lambda value: {"lo": value, "hi": value + 1, "md_i": value},
    ),
    "table": (table_entry, "order", 8, lambda value: {"i": value}),
    "stored": (stored_entry, "out", _PLANE_BYTES, lambda value: {"i": value}),
    "literal": (literal_entry, "x", _PLANE_BYTES, lambda value: {}),
    "reversed": (reversed_entry, "x", _PLANE_BYTES, lambda value: {}),
}
_RENDERS: dict[str, tuple[str, tuple[Subscript, ...]]] = {}


def _render(name: str) -> tuple[str, tuple[Subscript, ...]]:
    """The default config's code of a kernel and the scalar subscripts of its
    indexed tensor's accesses; one bind and one render a kernel."""
    if name not in _RENDERS:
        kernel, tensor, _step, _names = _KERNELS[name]
        with cpu_target():
            bound = cpu_bind(
                helion.kernel(kernel, backend="cute", static_shapes=True),
                _arguments(name),
            )
            assert bound.host_function is not None
            with bound.env, bound.host_function:
                program = match_mma_dag(bound.host_function.device_ir.graphs)
            assert program is not None
            source = bound.to_code(bound.config_spec.default_config())
        assert "md_base" in source
        _RENDERS[name] = (
            source,
            tuple(
                subscript
                for access in program.accesses
                if access.name == tensor
                for subscript in access.subscripts
                if subscript.kind == "scalar"
            ),
        )
    return _RENDERS[name]


class _Zero(int):
    """0, and what a call through any attribute of it gives."""

    def __getattr__(self, name: str) -> object:
        return lambda *args, **kwargs: _Zero()


class _Names(dict):
    """A name of the generated code that the test does not set is 0."""

    def __missing__(self, key: str) -> int:
        return _Zero()


def _places(source: str, tensor: str) -> list[tuple[ast.expr, int]]:
    """Every expression that places a tile of ``tensor``, with the bytes it
    counts in: the tensor's base address, the iteration bases over it, and
    the leading coordinate of every three-dim TMA request (0: a coordinate)."""
    tree = ast.parse(source)
    assigned = [
        (node.targets[0].id, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    ]
    bases = {
        name
        for name, value in assigned
        if name.startswith("md_base")
        and f"{tensor}.iterator.toint()" in ast.unparse(value)
    }
    places = [(value, 1) for name, value in assigned if name in bases]
    places += [
        (value, 1)
        for name, value in assigned
        if name.startswith("md_p")
        and any(isinstance(n, ast.Name) and n.id in bases for n in ast.walk(value))
    ]
    places += [
        (argument.elts[-1], 0)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "cp_async_bulk_tensor_shared_cta_global"
        for argument in node.args
        if isinstance(argument, ast.List) and len(argument.elts) == 3
    ]
    return places


def _value(place: ast.expr, tensor: str, names: dict[str, int]) -> int:
    environment = _Names(
        cutlass=SimpleNamespace(Int64=int, Int32=int),
        **{tensor: SimpleNamespace(iterator=SimpleNamespace(toint=lambda: 0))},
        **names,
    )
    code = compile(ast.Expression(place), "<place>", "eval")
    return int(eval(code, {"__builtins__": {}}, environment))


def _coordinates(name: str, value: int) -> list[tuple[int, int]]:
    """``(iterations ahead, coordinate)`` of every place of the kernel's code
    that holds the entry, at the entry's value.

    A place holds the entry of the iteration it is for: a ring's prologue
    asks for the planes of later iterations (``lo + 1``, ``md_i + 4``), beside
    terms that do not depend on the entry.  The count from the end tells the
    two apart: the place falls back by ``PLANES - 1`` steps where its own
    entry passes from -1 to 0, which is at the entry ``-ahead``, and what the
    place gives there is its other terms.  A place that uses the entry as it
    is has no such fall, and fails here."""
    _kernel, tensor, step, names = _KERNELS[name]
    found = []
    for place, counts_bytes in _places(_render(name)[0], tensor):
        unit = step if counts_bytes else 1
        if _value(place, tensor, names(_FAR)) == _value(place, tensor, names(_FAR + 1)):
            continue  # the place does not hold the entry
        at = {
            entry: _value(place, tensor, names(entry))
            for entry in range(-4 * PLANES, 2 * PLANES)
        }
        falls = [
            entry
            for entry in range(-4 * PLANES + 1, 2 * PLANES)
            if at[entry] - at[entry - 1] == (1 - PLANES) * unit
        ]
        assert len(falls) == 1, (ast.unparse(place), falls)
        coordinate, rest = divmod(
            _value(place, tensor, names(value)) - at[falls[0]], unit
        )
        assert rest == 0
        found.append((-falls[0], coordinate))
    assert found
    return found


@pytest.mark.parametrize("name", ["int", "host", "grid", "table", "stored"])
def test_a_scalar_entry_below_zero_counts_from_the_end(name: str) -> None:
    """An int argument, a host statement's value and a grid loop's coordinate
    index the operand, the table and the stored tensor from the end of the
    dim where they are negative: -1 is the last plane and ``-PLANES`` the
    first.  The lowering used the entry as it was, the plane ahead of the
    tensor."""
    assert all(subscript.end == PLANES for subscript in _render(name)[1])
    for value in (-1, -PLANES, 0, PLANES - 1):
        for ahead, coordinate in _coordinates(name, value):
            if -PLANES <= value + ahead < PLANES:
                assert coordinate == (value + ahead) % PLANES, (value, ahead)
    # PyTorch raises for an entry outside ``[-PLANES, PLANES)``; the code uses
    # it as it is, on either side.
    for value in (PLANES, -PLANES - 1):
        current = [c for ahead, c in _coordinates(name, value) if not ahead]
        assert current and set(current) == {value}


def test_a_negative_literal_entry_is_its_plane_from_the_end() -> None:
    """``x[-1]`` with a static size is the coordinate ``PLANES - 1`` in the
    base address and in every TMA request; it was -1."""
    source, subscripts = _render("literal")
    assert [(s.expr, s.end) for s in subscripts] == [(-1, PLANES)]
    places = _places(source, "x")
    bases = [_value(place, "x", {}) for place, counts_bytes in places if counts_bytes]
    assert bases[0] == (PLANES - 1) * _PLANE_BYTES
    # The leading coordinate of the operand's requests is a number (the
    # other operand's is a tile's base).
    requests = [
        _value(place, "x", {})
        for place, counts_bytes in places
        if not counts_bytes
        and all(n.id == "cutlass" for n in ast.walk(place) if isinstance(n, ast.Name))
    ]
    assert requests and set(requests) == {PLANES - 1}


def test_an_entry_that_its_grid_loop_keeps_above_zero_has_no_select() -> None:
    """``x[planes - 1 - b]`` over ``hl.grid(planes)`` is never negative: the
    loop's range shows it where its begin alone does not, and the entry
    keeps the code it had."""
    source, subscripts = _render("reversed")
    assert subscripts and all(subscript.end is None for subscript in subscripts)
    assert " < 0 and " not in source


def test_the_dim_an_entry_counts_from_is_no_part_of_a_comparison() -> None:
    """The matchers compare two accesses' subscripts as written: the same
    entry into dims of two sizes is one subscript."""
    entry = sympy.Symbol("i", integer=True)
    counted = Subscript("scalar", None, entry, end=sympy.Integer(PLANES))
    assert counted == Subscript("scalar", None, entry)
    assert hash(counted) == hash(Subscript("scalar", None, entry, end=sympy.Integer(3)))
