"""CPU tests: a kernel's own ``and`` / ``or`` on numbers in device code.

Python's ``a or b`` is ``a`` when ``a`` is true and ``b`` otherwise, and
``a and b`` the reverse: the result is one of the operands.  Device code has
no select between the operands, so the compiler has to know the answer while
the kernel is compiled.  With a symbolic number on the left and a true number
on the right (``n or 1``, ``n and 2``) it handed back one operand for every
value of ``n``; that is an error now.  The forms whose answer does not depend
on a value that device code computes stay as they were.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.triton_codegen import interpret_triton_selection
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("binds kernels and reads their generated code"),
]


def _int_or_literal(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + (n or 1)
    return out


def _int_and_literal(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + (n and 2)
    return out


def _float_or_literal(out: torch.Tensor, x: torch.Tensor, a: float) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + (a or 1.5)
    return out


def _float_and_literal(out: torch.Tensor, x: torch.Tensor, a: float) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + (a and 2.5)
    return out


def _two_ints_or_literal(
    out: torch.Tensor, x: torch.Tensor, n: int, m: int
) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + (n or m or 3)
    return out


def _tunable_or_literal(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    width = hl.register_tunable("width", EnumFragment((2, 4)))
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + (width or 1)
    return out


def _size_or_literal(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # With ``static_shapes=False`` the size is a symbol that the shape
    # environment declares positive.  Its truth is not taken from that: an
    # empty tensor has size 0.
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + (x.size(0) or 1)
    return out


def _float_difference_or_literal(
    out: torch.Tensor, x: torch.Tensor, a: float
) -> torch.Tensor:
    # ``a - a`` is no number to the compiler: it is NaN for an infinite ``a``.
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + ((a - a) or 1.5)
    return out


def _vectors() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.full((6,), -7.0), torch.arange(6, dtype=torch.float32) + 1


def _refusal(
    function: Callable[..., torch.Tensor],
    scalars: tuple[object, ...],
    **settings: object,
) -> str:
    """The text of the error that binding ``function`` raises."""
    kernel = helion.kernel(
        function, backend="triton", autotune_effort="none", **settings
    )
    with mock_cuda_unavailable(), pytest.raises(exc.TypeInferenceError) as refusal:
        cpu_bind(kernel, (*_vectors(), *scalars))
    message = str(refusal.value)
    assert "in device code" in message
    assert "evaluate the expression there" in message
    return message


@pytest.mark.parametrize(
    ("function", "scalars", "settings", "text"),
    [
        (_int_or_literal, (5,), {}, "Or not supported on a symbolic int and 1 "),
        (_int_and_literal, (5,), {}, "And not supported on a symbolic int and 2 "),
        (_float_or_literal, (0.5,), {}, "Or not supported on a symbolic float and 1.5"),
        (
            _float_and_literal,
            (0.5,),
            {},
            "And not supported on a symbolic float and 2.5",
        ),
        (
            _two_ints_or_literal,
            (5, 7),
            {},
            "Or not supported on a symbolic value and 3",
        ),
        (_tunable_or_literal, (), {}, "Or not supported on a symbolic int and 1 "),
        (
            _size_or_literal,
            (),
            {"static_shapes": False},
            "Or not supported on a symbolic int and 1 ",
        ),
        (
            _float_difference_or_literal,
            (0.5,),
            {},
            "Or not supported on a symbolic float and 1.5",
        ),
    ],
)
def test_an_operand_chosen_by_the_truth_of_a_symbolic_number_is_refused(
    function: Callable[..., torch.Tensor],
    scalars: tuple[object, ...],
    settings: dict[str, object],
    text: str,
) -> None:
    """Binding the kernel names the operands and what to write instead."""
    assert text in _refusal(function, scalars, **settings)


# The places inside a test that are values again.  Each kernel is the same
# ``if`` with another test, or an arm of a conditional expression.


def _compared(out: torch.Tensor, x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        if (n and 2) == 2:
            out[tile] = x[tile] + 1
        else:
            out[tile] = x[tile] - 1
    return out


def _an_argument(out: torch.Tensor, x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        if torch.any(x[tile] > (n and 2)):
            out[tile] = x[tile] + 1
        else:
            out[tile] = x[tile] - 1
    return out


def _a_subscript(out: torch.Tensor, x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        if x[n and 2] < 2.5:
            out[tile] = x[tile] + 1
        else:
            out[tile] = x[tile] - 1
    return out


def _an_arithmetic_operand(
    out: torch.Tensor, x: torch.Tensor, n: int, m: int
) -> torch.Tensor:
    # This kernel and ``_assigned_ahead_of_the_test`` were right for every
    # ``n`` before the refusal: the sum and the name are only tested.  The
    # compiler sees a value all the same, the one that was wrong for any other
    # use, so both are an error (the Compatibility paragraph of the commit
    # that added this test names the two kinds).  ``if n and 2:`` compiles.
    for tile in hl.tile(out.size(0)):
        if (n and 2) + 0:
            out[tile] = x[tile] + 1
        else:
            out[tile] = x[tile] - 1
    return out


def _nested_and_compared(
    out: torch.Tensor, x: torch.Tensor, n: int, m: int
) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        if ((n and 2) or 0) == 2:
            out[tile] = x[tile] + 1
        else:
            out[tile] = x[tile] - 1
    return out


def _assigned_ahead_of_the_test(
    out: torch.Tensor, x: torch.Tensor, n: int, m: int
) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        chosen = n and 2
        if chosen:
            out[tile] = x[tile] + 1
        else:
            out[tile] = x[tile] - 1
    return out


def _compared_inside_an_operand(
    out: torch.Tensor, x: torch.Tensor, n: int, m: int
) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        if ((n and 2) == 2) and m > 1:
            out[tile] = x[tile] + 1
        else:
            out[tile] = x[tile] - 1
    return out


def _an_arm(out: torch.Tensor, x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + ((n and 2) if x.size(0) > 3 else 4)
    return out


def _after_a_truth_only_one(
    out: torch.Tensor, x: torch.Tensor, n: int, m: int
) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + (not (m and 3)) + (n and 2)
    return out


# One case per place, not a grid: each is a way for "truth only" to reach a
# value (the same test with another expression, or the expression beside it).
@pytest.mark.parametrize(
    "function",
    [
        _compared,
        _an_argument,
        _a_subscript,
        _an_arithmetic_operand,
        _nested_and_compared,
        _assigned_ahead_of_the_test,
        _compared_inside_an_operand,
        _an_arm,
        _after_a_truth_only_one,
    ],
)
def test_a_value_inside_or_beside_a_test_is_refused(
    function: Callable[..., torch.Tensor],
) -> None:
    """Only the test itself asks for the truth of ``n and 2``.  What a test is
    built from uses its value: an operand of a comparison or of arithmetic, an
    argument, a subscript, a name assigned ahead of it, an arm of a
    conditional expression.  So does a value that follows an operand of
    ``not``."""
    assert "And not supported on a symbolic int and 2 " in _refusal(function, (5, 7))


def _kept_forms(
    out: torch.Tensor, x: torch.Tensor, n: int, m: int, a: float
) -> torch.Tensor:
    # Host statements are Python's own.
    host_or = n or 1
    host_and = n and 2
    for tile in hl.tile(out.size(0)):
        # A concrete left operand decides while the kernel is compiled.
        out[tile, 0] = x[tile] + (2 and n)
        out[tile, 1] = x[tile] + (0 or n)
        # A false right operand: both answers are the same number.
        out[tile, 2] = x[tile] + (n or 0)
        out[tile, 3] = x[tile] + (n and 0)
        out[tile, 4] = x[tile] + (a or 0.0)
        # Bools: comparisons, beside each other and beside a literal.  (The
        # bools are no arguments: the interpreter of Triton 3.7 takes none.)
        out[tile, 5] = x[tile] + (n > 2 and m > 3)
        out[tile, 6] = x[tile] + (n > 2 or m > 3)
        out[tile, 7] = x[tile] + (n > 2 or True)
        out[tile, 8] = x[tile] + (n > 2 and True)
        out[tile, 9] = x[tile] + (n > 2 and False)
        out[tile, 10] = x[tile] + (0 < n < 6)
        out[tile, 11] = x[tile] + host_or
        out[tile, 12] = x[tile] + host_and
    return out


def _pythons_values(n: int, m: int, a: float) -> list[float]:
    return [
        float(value)
        for value in (
            2 and n,
            0 or n,
            n or 0,
            n and 0,
            a or 0.0,
            n > 2 and m > 3,
            n > 2 or m > 3,
            n > 2 or True,
            n > 2 and True,
            n > 2 and False,
            0 < n < 6,
            n or 1,
            n and 2,
        )
    ]


def _triton_code(
    function: Callable[..., torch.Tensor], args: tuple[object, ...]
) -> str:
    kernel = helion.kernel(function, backend="triton", autotune_effort="none")
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        return bound.to_code(bound.config_spec.default_config())


def _interpreted(
    function: Callable[..., torch.Tensor],
    args: tuple[object, ...],
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: str | None = None,
) -> torch.Tensor:
    """The result of Triton's code for ``function`` (``code``, or bound here
    for ``args``) on Triton's CPU interpreter."""
    if code is None:
        code = _triton_code(function, args)
    result = interpret_triton_selection(code, args, path, monkeypatch)
    assert isinstance(result, torch.Tensor)
    return result


# The code of ``_kept_forms``, bound once: its scalars are arguments.
_KEPT_FORMS_CODE: list[str] = []


@pytest.mark.parametrize("scalars", [(5, 7, 0.0), (0, 7, 1.25), (9, 1, -2.5)])
def test_and_or_whose_answer_is_known_at_compile_time_are_pythons(
    scalars: tuple[int, int, float],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Triton's code on its CPU interpreter against Python's own values."""
    x = torch.arange(6, dtype=torch.float32) + 1
    args = (torch.full((6, 13), -7.0), x, *scalars)
    if not _KEPT_FORMS_CODE:
        _KEPT_FORMS_CODE.append(_triton_code(_kept_forms, args))
    result = _interpreted(
        _kept_forms, args, tmp_path / "and_or.py", monkeypatch, _KEPT_FORMS_CODE[0]
    )
    torch.testing.assert_close(
        result, x[:, None] + torch.tensor(_pythons_values(*scalars))
    )


def _truth_only_forms(
    out: torch.Tensor, x: torch.Tensor, n: int, m: int
) -> torch.Tensor:
    # ``n or 1`` is always true, which the linter says too (SIM222): that the
    # compiler takes the 1 for its truth is what the test holds.
    for tile in hl.tile(out.size(0)):
        if n and 2:
            out[tile, 0] = x[tile] + 1
        else:
            out[tile, 0] = x[tile] - 1
        if n or 1:  # noqa: SIM222
            out[tile, 1] = x[tile] + 1
        else:
            out[tile, 1] = x[tile] - 1
        if (n and 2) or (m and 3):
            out[tile, 2] = x[tile] + 1
        else:
            out[tile, 2] = x[tile] - 1
        out[tile, 3] = x[tile] + (not (n and 2))
        out[tile, 4] = x[tile] + (not (n or 1))  # noqa: SIM222
        out[tile, 5] = x[tile] + (3 if (n or 1) else 4)  # noqa: SIM222
        if not (n and 2):
            out[tile, 6] = x[tile] + 1
        else:
            out[tile, 6] = x[tile] - 1
        # Last: ``bool()`` of a symbol decides it for what follows.
        out[tile, 7] = x[tile] + bool(n and 2)
    return out


@pytest.mark.parametrize("scalars", [(5, 7), (0, 7), (0, 0)])
def test_and_or_of_which_only_the_truth_is_used_need_no_select(
    scalars: tuple[int, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test of an ``if`` and the operand of ``not`` ask for the truth of
    ``n and 2``, which is the truth of ``n`` for every ``n``.  (Bound for
    every case: ``bool()`` of a symbol decides its value for the kernel.)"""
    n, m = scalars
    x = torch.arange(6, dtype=torch.float32) + 1
    args = (torch.full((6, 8), -7.0), x, n, m)
    result = _interpreted(_truth_only_forms, args, tmp_path / "truth.py", monkeypatch)
    expected = [
        1 if (n and 2) else -1,
        1,
        1 if ((n and 2) or (m and 3)) else -1,
        not (n and 2),
        False,
        3,
        -1 if (n and 2) else 1,
        bool(n and 2),
    ]
    torch.testing.assert_close(
        result, x[:, None] + torch.tensor([float(value) for value in expected])
    )


def _while_number_and_literal(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        acc = x[tile]
        while n and 2:
            acc = acc + 1
        out[tile] = acc
    return out


def test_the_test_of_a_while_asks_for_the_truth_only() -> None:
    """Rendered and not run: a ``while`` over numbers cannot end, since a
    device loop carries tensors only."""
    code = _triton_code(_while_number_and_literal, (*_vectors(), 5))
    assert "while_cond = n\n" in code


def _left_operands_that_are_numbers(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        out[tile, 0] = x[tile] + ((n - n) or 3)
        out[tile, 1] = x[tile] + ((n - n) and 3)
        out[tile, 2] = x[tile] + ((n - n + 5) or 3)
        out[tile, 3] = x[tile] + ((n - n + 5) and 3)
    return out


def test_a_symbolic_left_operand_that_is_a_number_has_a_known_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``n - n`` is symbolic and always 0: Python's operand is known while the
    kernel is compiled, as for a literal."""
    x = torch.arange(6, dtype=torch.float32) + 1
    args = (torch.full((6, 4), -7.0), x, 9)
    result = _interpreted(
        _left_operands_that_are_numbers, args, tmp_path / "known.py", monkeypatch
    )
    torch.testing.assert_close(result, x[:, None] + torch.tensor([3.0, 0.0, 5.0, 3.0]))
