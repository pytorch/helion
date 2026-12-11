"""An unpacking or a literal subscript that Python refuses is a typed error
when the kernel is compiled: each was an InternalError."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import pytest
import torch

from helion import exc
from helion._testing import matchesBackends
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cpu_generated_code import bind_on_cpu
from helion._testing.cpu_generated_code import default_code_once
from helion._testing.cpu_generated_code import eager_reference
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.cpu_generated_code import small_rows
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("binds kernels, which ref mode does not"),
]

Items = tuple[Any, ...]
PAIRS = ((1, 10), (2, 20), (3, 30))


def too_few_items(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    pair = (1, 2)
    a, b, c = pair
    for tile in hl.tile(x.size(0)):
        out[tile, :] = x[tile, :] + (a + b + c)
    return out


def too_many_items(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    triple = (1, 2, 3)
    a, b = triple
    for tile in hl.tile(x.size(0)):
        out[tile, :] = x[tile, :] + (a + b)
    return out


def too_few_items_beside_a_star(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    single = (1,)
    a, b, *rest = single
    for tile in hl.tile(x.size(0)):
        out[tile, :] = x[tile, :] + (a + b + len(rest))
    return out


def too_few_items_in_the_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        a, b, c = (x[tile, :], x[tile, :])
        out[tile, :] = a + b + c
    return out


def filtered_list_into_three(x: torch.Tensor, items: Items) -> torch.Tensor:
    """Three names for the list: right in the run that keeps three."""
    out = torch.empty_like(x)
    kept = [c for c in items if c[0] > 0]
    a, b, c = kept
    for tile in hl.tile(x.size(0)):
        out[tile, :] = x[tile, :] + (c[0] - a[0] + len(b))
    return out


def filtered_list_beside_a_star(x: torch.Tensor, items: Items) -> torch.Tensor:
    out = torch.empty_like(x)
    kept = [c for c in items if c[0] > 0]
    first, second, *rest = kept
    for tile in hl.tile(x.size(0)):
        out[tile, :] = x[tile, :] + (second[0] - first[0] + len(rest))
    return out


def element_into_three(x: torch.Tensor, items: Items) -> torch.Tensor:
    """Three names for a pair: Python's ValueError, when an element is
    kept."""
    out = torch.empty_like(x)
    kept = [c for c in items if c[0] > 0]
    a, b, c = kept[0]
    for tile in hl.tile(x.size(0)):
        out[tile, :] = x[tile, :] + (a + b + c)
    return out


def item_of_none(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    nothing = None
    v = nothing[0]  # pyrefly: ignore [unsupported-operation]
    for tile in hl.tile(x.size(0)):
        out[tile, :] = x[tile, :] + v
    return out


def item_of_a_number(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    seven = 7
    v = seven[0]  # pyrefly: ignore [bad-index]
    for tile in hl.tile(x.size(0)):
        out[tile, :] = x[tile, :] + v
    return out


def item_past_a_string(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    name = "ab"
    letter = name[5]
    for tile in hl.tile(x.size(0)):
        out[tile, :] = x[tile, :] + len(letter)
    return out


def unpackings_that_fit(x: torch.Tensor, items: Items) -> torch.Tensor:
    out = torch.empty_like(x)
    a, b = (1, 2)
    first, *rest = (1, 2, 3)
    *front, last = (4,)
    kept = [c for c in items if c[0] > 0]
    left, right = kept[0]
    letter = "ab"[1]
    total = a + b + first + len(rest) + len(front) + last + left + right + len(letter)
    for tile in hl.tile(x.size(0)):
        out[tile, :] = x[tile, :] + total
    return out


def none_beside_the_list(x: torch.Tensor, items: Items) -> torch.Tensor:
    """As many names as the typing holds items, for a list whose contents
    depend on the run: right in the run that keeps one element."""
    out = torch.empty_like(x)
    kept = [c for c in items if c > 0]
    first, tag = [*kept, None]
    for tile in hl.tile(x.size(0)):
        if tag is None:
            out[tile, :] = x[tile, :] + first
        else:
            out[tile, :] = x[tile, :] - first
    return out


def _backend(request: pytest.FixtureRequest) -> str:
    if matchesBackends(["cute"]):
        return "cute"
    request.getfixturevalue("cpu_codegen")
    return "triton"


@skipUnlessBackends(["triton", "cute"])
def test_unpacking_into_another_number_of_names_is_a_typed_error(
    request: pytest.FixtureRequest,
) -> None:
    backend = _backend(request)
    # Python's "not enough values to unpack" and "too many values to
    # unpack", in the host code and in the loop.
    for fn, size in (
        (too_few_items, "3"),
        (too_many_items, "2"),
        (too_few_items_in_the_loop, "3"),
        # Beside a star the names are a lower bound.
        (too_few_items_beside_a_star, "at least 2"),
    ):
        with pytest.raises(
            exc.FailedToUnpackTupleAssign, match=f"a sequence of size {size},"
        ):
            bind_on_cpu(backend, fn, (small_rows(),))
    # A filtered list is typed from one of its elements: the number of its
    # items is the run's, and the error says so.
    for fn, held in (
        (filtered_list_into_three, 1),
        (filtered_list_beside_a_star, 1),
        (element_into_three, 2),
    ):
        with pytest.raises(
            exc.TypeInferenceError,
            match="whose contents are known only when the kernel runs. "
            f"Its typing holds {held}, which may not be the number of its items",
        ):
            bind_on_cpu(backend, fn, (small_rows(), PAIRS))


@skipUnlessBackends(["triton", "cute"])
def test_a_subscript_that_python_refuses_is_a_typed_error(
    request: pytest.FixtureRequest,
) -> None:
    backend = _backend(request)
    for fn, text in (
        (item_of_none, "TypeError: 'NoneType' object is not subscriptable"),
        (item_of_a_number, "TypeError: 'int' object is not subscriptable"),
        (item_past_a_string, "IndexError: string index out of range"),
    ):
        with pytest.raises(exc.TypeInferenceError, match=text):
            bind_on_cpu(backend, fn, (small_rows(),))


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize(
    ("fn", "items"),
    [(unpackings_that_fit, PAIRS), (none_beside_the_list, (5, -1, -2))],
    ids=lambda value: getattr(value, "__name__", ""),
)
def test_unpackings_and_subscripts_that_fit_compile_and_are_right(
    fn: Callable[..., torch.Tensor],
    items: Items,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _backend(request)
    args = (small_rows(), items)
    code = default_code_once(backend, fn, args)
    actual = run_on_cpu(backend, code, args, tmp_path, monkeypatch)
    torch.testing.assert_close(actual, eager_reference(fn, args))
