"""CPU tests: a symbolic bool compared with 0, with 1 or by identity.

Python compares a bool with a number as 0 or 1 (``True == 1``), and two bools
are one object exactly when they are equal.  sympy's ``Eq`` of a relation and
an integer is false, and ``is`` compares two Python objects, so in device
code ``(n > 5) == 1`` and ``(n > 5) is True`` would be ``False`` for every
``n``.  Device code refuses these comparisons; a host statement leaves them
to Python.  The kernels that bind are run in Triton's CPU interpreter against
Python's own answers.
"""

from __future__ import annotations

import math
import operator
import re
from typing import TYPE_CHECKING

import pytest
import torch
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import helion
from helion import exc
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("binds kernels and runs their code in an interpreter"),
]

ROWS = 12


def _ne_of_a_symbolic_bool_raises() -> bool:
    """One ``!=`` of a symbolic bool with a bool.  A PyTorch without a
    ``!=`` of symbolic bools leaves it to Python, which asks the truth of
    their ``==``, and its shape environment has no answer for that one (a
    ``TypeError``): a kernel that writes the comparison does not bind."""
    n = ShapeEnv().create_unbacked_symint()
    try:
        operator.ne(False, n > 5)
    except TypeError:
        return True
    return False


def _interpreter_refuses_a_bool_argument() -> bool:
    """One bool handed to Triton's CPU interpreter as a kernel's scalar
    argument: an interpreter that stores it in more bits than its type has
    raises a ``ValueError``.  Where no Triton is installed (the TPU and
    pallas-interpret jobs collect this module) no interpreter refuses
    anything, and the module's marker skips its tests."""
    # `interpreter._implicit_cvt` is private to Triton and this runs at
    # import: checked with Triton 3.7.1 (it raises), 3.8.0 and 3.9.0 (they
    # convert the bool).  A Triton that renames it fails the collection of
    # this module, not one test.
    try:
        from triton.runtime import interpreter
    except ImportError:
        return False
    try:
        interpreter._implicit_cvt(True)
    except ValueError:
        return True
    return False


needs_ne_of_symbolic_bools = pytest.mark.skipif(
    _ne_of_a_symbolic_bool_raises(),
    reason="the installed PyTorch raises a TypeError for != of a symbolic bool",
)
needs_a_bool_argument_in_the_interpreter = pytest.mark.skipif(
    _interpreter_refuses_a_bool_argument(),
    reason="Triton's CPU interpreter refuses a bool argument of a kernel",
)

# One bind per kernel and process, at scalars that no test passes: the code
# of a kernel is the same for every value of its scalar arguments, so each
# test runs that code with its own values.  An answer taken at the value of
# the bind fails.
_CODE: dict[str, str] = {}


def _tensors() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.full((ROWS, 16), -7.0), torch.arange(16, dtype=torch.float32)


def _kernel(function: Callable[..., torch.Tensor]) -> helion.Kernel:
    # Static shapes: a comparison of a size is a Python bool.
    return helion.kernel(
        function, backend="triton", autotune_effort="none", static_shapes=True
    )


def _run(
    function: Callable[..., torch.Tensor],
    bound_at: tuple[float, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *scalars: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    out, x = _tensors()
    if function.__name__ not in _CODE:
        with mock_cuda_unavailable():
            bound = cpu_bind(_kernel(function), (out, x, *bound_at))
            _CODE[function.__name__] = bound.to_code(helion.Config(block_sizes=[4]))
    interpret_triton_selection(
        _CODE[function.__name__],
        (out, x, *scalars),
        tmp_path / f"{function.__name__}.py",
        monkeypatch,
    )
    return out, x


def _refused(function: Callable[..., torch.Tensor], message: str) -> None:
    out, x = _tensors()
    with (
        mock_cuda_unavailable(),
        pytest.raises(exc.TypeInferenceError, match=re.escape(message)),
    ):
        cpu_bind(_kernel(function), (out, x, 7.0, 9))


def _python_answers(flag: bool) -> list[bool]:
    """The comparisons of the two kernels below, on a Python bool."""
    return [
        flag == True,  # noqa: E712
        False != flag,  # noqa: E712, SIM300
        flag == 2,
        flag != -1,
        flag == 1.0,
        flag is not None,
    ]


def _argument_bool(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((n > 5) == True)  # noqa: E712
        out[1, tile] = x[tile] + (False != (n > 5))  # noqa: E712, SIM300
        out[2, tile] = x[tile] + ((n > 5) == 2)
        out[3, tile] = x[tile] + ((n > 5) != -1)
        out[4, tile] = x[tile] + ((n > 5) == 1.0)
        out[5, tile] = x[tile] + ((n > 5) is not None)
    return out


@needs_ne_of_symbolic_bools
@pytest.mark.parametrize("n", [9, 3])
def test_the_comparisons_that_the_refusals_name_are_computed(
    n: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``==`` and ``!=`` with a bool are what the refusals say to write.  A
    number that no bool equals, a float and the identity with what is no
    bool keep their path as well."""
    out, x = _run(_argument_bool, (6,), tmp_path, monkeypatch, n)
    expected = torch.stack([x + float(answer) for answer in _python_answers(n > 5)])
    torch.testing.assert_close(out[:6], expected)


def _loop_symbol_bool(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first = tile.begin == 0
        out[0, tile] = x[tile] + (first == True)  # noqa: E712
        out[1, tile] = x[tile] + (False != first)  # noqa: E712, SIM300
        out[2, tile] = x[tile] + (first == 2)
        out[3, tile] = x[tile] + (first != -1)
        out[4, tile] = x[tile] + (first == 1.0)
        out[5, tile] = x[tile] + (first is not None)
    return out


@needs_ne_of_symbolic_bools
def test_the_computed_comparisons_follow_a_loop_symbol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The comparison follows each tile: no answer is taken once for all."""
    out, x = _run(_loop_symbol_bool, (6,), tmp_path, monkeypatch, 9)
    first = torch.arange(16) // 4 == 0
    in_first, elsewhere = _python_answers(True), _python_answers(False)
    expected = torch.stack(
        [
            torch.where(first, x + float(yes), x + float(no))
            for yes, no in zip(in_first, elsewhere, strict=True)
        ]
    )
    torch.testing.assert_close(out[:6], expected)


def _two_bools(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first = tile.begin == 0
        out[0, tile] = x[tile] + (first == (n > 5))
        out[1, tile] = x[tile] + ((n > 5) != first)
        # One name is one object.
        out[2, tile] = x[tile] + (first is first)
        out[3, tile] = x[tile] + (first != first)
        # A bool of two bools, compared with a bool.
        out[4, tile] = x[tile] + ((first == (n > 5)) == True)  # noqa: E712
    return out


@needs_ne_of_symbolic_bools
@pytest.mark.parametrize("n", [9, 3])
def test_two_symbolic_bools_compare_by_equality_and_one_name_with_itself(
    n: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, x = _run(_two_bools, (6,), tmp_path, monkeypatch, n)
    first = torch.arange(16) // 4 == 0
    big = n > 5
    expected = torch.stack(
        [x + (first == big), x + (first != big), x + 1, x + 0, x + (first == big)]
    )
    torch.testing.assert_close(out[:5], expected)


def _size_bool_beside_a_symbolic_int(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((x.size(0) > 8) == n - 8)
        out[1, tile] = x[tile] + (n - 8 != (x.size(0) > 8))
        out[2, tile] = x[tile] + ((x.size(0) > 8) < n - 8)
        out[3, tile] = x[tile] + (n - 8 >= (x.size(0) > 8))
    return out


@pytest.mark.parametrize("n", [9, 12, 3])
def test_a_python_bool_beside_a_symbolic_int_is_0_or_1(
    n: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With static shapes ``x.size(0) > 8`` is ``True``; ``n - 8`` is 1, 4 or
    -5.  sympy's ``Eq`` of the two is false for every ``n``, and it has no
    order for them."""
    out, x = _run(_size_bool_beside_a_symbolic_int, (6,), tmp_path, monkeypatch, n)
    number = n - 8
    answers = [number == True, number != True, number > True, number >= True]  # noqa: E712
    expected = torch.stack([x + float(answer) for answer in answers])
    torch.testing.assert_close(out[:4], expected)


def _bool_beside_an_int_argument(
    out: torch.Tensor, x: torch.Tensor, n: int, m: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((n > 5) == m)
        out[1, tile] = x[tile] + (m != (tile.begin == 0))
        # No bool is an int: the identity of the two stays Python's.
        out[2, tile] = x[tile] + ((n > 5) is m)
    return out


@pytest.mark.parametrize("m", [1, 0, 2])
def test_a_symbolic_bool_beside_an_int_argument_is_compared_in_the_kernel(
    m: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sympy keeps ``Eq`` of a relation and a plain symbol, so the kernel
    compares the two: not refused, and right."""
    out, x = _run(_bool_beside_an_int_argument, (6, 3), tmp_path, monkeypatch, 9, m)
    first = torch.arange(16) // 4 == 0
    expected = torch.stack([x + float(m == 1), x + (first != m), x + 0])
    torch.testing.assert_close(out[:3], expected)


def _host_comparisons(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    one = (a > 5.0) == 1
    same = (a > 5.0) is True
    expression = (n > 5) == n - 8
    integer = (n > 5) == 1
    member = (n > 5) in (0, 1)
    # With static shapes the size's comparison is a Python bool.
    sized = (x.size(0) > 8) == n - 8
    ordered = (x.size(0) > 8) < n - 8
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + one
        out[1, tile] = x[tile] + same
        out[2, tile] = x[tile] + expression
        out[3, tile] = x[tile] + integer
        out[4, tile] = x[tile] + member
        out[5, tile] = x[tile] + sized
        out[6, tile] = x[tile] + ordered
        if integer:
            out[7, tile] = x[tile] + 1
        else:
            out[7, tile] = x[tile] + 2
    return out


@needs_a_bool_argument_in_the_interpreter
@pytest.mark.parametrize(("a", "n"), [(7.0, 9), (2.0, 3), (float("nan"), 12)])
def test_a_host_statement_is_evaluated_when_the_kernel_is_called(
    a: float, n: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python evaluates a host statement's comparison when the kernel is
    called, so it is not refused, also where device code refuses the same
    comparison.  It has no value in the trace: a device loop that reads the
    host variable gets what Python computed, and not the constant that sympy
    has for the comparison."""
    out, x = _run(_host_comparisons, (6.0, 6), tmp_path, monkeypatch, a, n)
    answers = [
        (a > 5.0) == 1,
        (a > 5.0) is True,
        (n > 5) == n - 8,
        (n > 5) == 1,
        (n > 5) in (0, 1),
        n - 8 == True,  # noqa: E712
        n - 8 > True,
    ]
    expected = torch.stack(
        [
            *(x + float(answer) for answer in answers),
            x + (1 if (n > 5) == 1 else 2),
        ]
    )
    torch.testing.assert_close(out[:8], expected)


def _argument_bool_equals_1(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((n > 5) == 1)
    return out


def _0_differs_from_loop_symbol_bool(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + (0 != (tile.begin == 0))  # noqa: SIM300
    return out


def _float_bool_equals_1(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((a > 5.0) == 1)
    return out


def _not_of_a_float_comparison_equals_0(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        # Compared with False in place of 0 this would add 1 for a NaN,
        # where Python adds 0: the value of the `not` is `a <= 5.0`.
        out[0, tile] = x[tile] + ((not (a > 5.0)) == 0)
    return out


def _folded_float_comparisons_equal_1(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        # sympy folds the `|` to `true`: no float is left in the value, and
        # Python's answer for a NaN is False.
        out[0, tile] = x[tile] + (((a > 5.0) | (a <= 5.0)) == 1)
    return out


def _not_of_an_integer_times_inf_equals_0(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        # Every symbol is an integer, and `n * math.inf` is a NaN at n = 0.
        out[0, tile] = x[tile] + ((not (n * math.inf > 5.0)) == 0)
    return out


@pytest.mark.parametrize(
    ("function", "spelling"),
    [
        (_argument_bool_equals_1, "=="),
        (_0_differs_from_loop_symbol_bool, "!="),
        (_float_bool_equals_1, "=="),
        (_not_of_a_float_comparison_equals_0, "=="),
        (_folded_float_comparisons_equal_1, "=="),
        (_not_of_an_integer_times_inf_equals_0, "=="),
    ],
)
def test_a_symbolic_bool_beside_0_or_1_is_refused(
    function: Callable[..., torch.Tensor], spelling: str
) -> None:
    """sympy's ``Eq`` of a relation and an integer is false: the answer would
    be ``False`` for ``==`` and ``True`` for ``!=`` whatever the bool is.
    Whatever the bool compares: it is not computed from the bool's value,
    which for a comparison of a float can be wrong for a NaN in ways that the
    value does not show."""
    _refused(
        function,
        f"`{spelling}` is not supported in device code between a symbolic bool "
        "and 0 or 1",
    )


def _argument_bool_equals_expression(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((n > 5) == n - 8)
    return out


def _expression_differs_from_loop_symbol_bool(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + (n - 8 != (tile.begin == 0))
    return out


def _float_bool_equals_expression(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((a > 5.0) == n - 8)
    return out


@pytest.mark.parametrize(
    ("function", "spelling"),
    [
        (_argument_bool_equals_expression, "=="),
        (_expression_differs_from_loop_symbol_bool, "!="),
        (_float_bool_equals_expression, "=="),
    ],
)
def test_a_symbolic_bool_beside_an_integer_expression_is_refused(
    function: Callable[..., torch.Tensor], spelling: str
) -> None:
    """sympy's ``Eq`` of a relation and ``n - 8`` is false as well."""
    _refused(
        function,
        f"`{spelling}` is not supported in device code between a symbolic bool "
        "and an integer expression (`n - 8`)",
    )


def _argument_bool_is_true(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((n > 5) is True)
    return out


def _false_is_not_loop_symbol_bool(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + (False is not (tile.begin == 0))
    return out


def _two_bools_by_identity(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((tile.begin == 0) is (a > 5.0))
    return out


def _one_expression_written_twice(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        # Two evaluations of one expression are two objects.
        out[0, tile] = x[tile] + ((n > 5) is (n > 5))
    return out


@pytest.mark.parametrize(
    ("function", "spelling"),
    [
        (_argument_bool_is_true, "is"),
        (_false_is_not_loop_symbol_bool, "is not"),
        (_two_bools_by_identity, "is"),
        (_one_expression_written_twice, "is"),
    ],
)
def test_the_identity_of_a_symbolic_bool_with_a_bool_is_refused(
    function: Callable[..., torch.Tensor], spelling: str
) -> None:
    """``is`` compares two Python objects while the kernel is traced:
    ``b is True`` would be ``False`` whatever ``b`` is."""
    _refused(
        function,
        f"`{spelling}` is not supported in device code between a symbolic bool "
        "and a bool",
    )


def _argument_bool_in_0_1(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((n > 5) in (0, 1))
    return out


def _loop_symbol_bool_not_in_1(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((tile.begin == 0) not in [1, 3])
    return out


def _0_in_two_bools(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + (0 in (n > 5, a > 5.0))
    return out


def _pair_in_pairs(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((n > 5, 1) in ((0, 0), (1, 1)))
    return out


def _list_not_in_lists(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ([tile.begin == 0] not in ([1], [2]))
    return out


def _size_bool_in_expressions(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    # With static shapes the size's comparison is a Python bool.
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((x.size(0) > 8) in (n - 8, 7))
    return out


@pytest.mark.parametrize(
    ("function", "spelling"),
    [
        (_argument_bool_in_0_1, "in"),
        (_loop_symbol_bool_not_in_1, "not in"),
        (_0_in_two_bools, "in"),
        (_pair_in_pairs, "in"),
        (_list_not_in_lists, "not in"),
        (_size_bool_in_expressions, "in"),
    ],
)
def test_membership_of_a_symbolic_bool_beside_0_or_1_is_refused(
    function: Callable[..., torch.Tensor], spelling: str
) -> None:
    """Python's membership test asks ``==`` of the two, which sympy decides:
    ``(n > 5) in (0, 1)`` would be ``False`` for every ``n``.  Of a sequence
    and a member that is one it asks the ``==`` of their items, and a Python
    bool beside an integer expression is the same question."""
    _refused(
        function,
        f"`{spelling}` is not supported in device code where it compares a "
        "symbolic bool with 0, 1 or an integer expression (`b in (0, 1)`)",
    )


def _tuple_equals_1(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((n > 5,) == (1,))
    return out


def _second_item_equals_0(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((1, tile.begin == 0) == (1, 0))
    return out


def _list_equals_1(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ([a > 5.0] == [1])
    return out


def _nested_tuple_equals_1(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + (((n > 5,),) == ((1,),))
    return out


def _tuple_equals_an_expression(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((n > 5,) == (n - 8,))
    return out


def _size_bool_in_a_tuple(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((x.size(0) > 8,) == (n,))
    return out


@pytest.mark.parametrize(
    "function",
    [
        _tuple_equals_1,
        _second_item_equals_0,
        _list_equals_1,
        _nested_tuple_equals_1,
        _tuple_equals_an_expression,
        _size_bool_in_a_tuple,
    ],
)
def test_sequences_whose_items_ask_a_decided_comparison_are_refused(
    function: Callable[..., torch.Tensor],
) -> None:
    """Python's ``==`` of two tuples or two lists asks ``==`` of each pair of
    items: ``(n > 5,) == (1,)`` was ``False`` for every ``n``, also in a
    nested tuple, in any place, and for a Python bool beside a symbolic
    int."""
    _refused(
        function,
        "`==` is not supported in device code between two sequences where it "
        "compares a symbolic bool with 0, 1 or an integer expression, or a "
        "bool with a symbolic int (`(b, 1) == (1, 1)`)",
    )


def _equals_1(value: object) -> object:
    return value == 1


def _differs_from_0(value: object) -> object:
    return value != 0


def _two_if_1(value: object) -> int:
    return 2 if value == 1 else 3


def _one_if_same(left: object, right: object) -> int:
    return 1 if left == right else 0


def _operator_eq(out: torch.Tensor, x: torch.Tensor, a: float, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + operator.eq(n > 5, 1)
    return out


def _operator_ne(out: torch.Tensor, x: torch.Tensor, a: float, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + operator.ne(1, tile.begin == 0)
    return out


def _helper_equals_1(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + _equals_1(a > 5.0)
    return out


def _helper_differs_from_0(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + _differs_from_0(n > 5)
    return out


def _helper_branches_on_1(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + _two_if_1(n > 5)
    return out


def _helper_compares_tuples(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + _one_if_same((n > 5,), (1,))
    return out


def _helper_makes_the_bool(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    # The helper is given the argument and compares its own bool of it.
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + _one_if_same(n - 8, n > 5)
    return out


def _helper_compares_a_size_bool(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + _one_if_same(x.size(0) > 8, n - 8)
    return out


def _comparisons() -> tuple[object, ...]:
    return (
        torch.SymBool.__eq__,
        torch.SymBool.__ne__,
        torch.SymInt.__eq__,
        torch.SymInt.__ne__,
    )


_TORCHS_COMPARISONS = _comparisons()


def _host_statement_calls_a_helper(
    out: torch.Tensor, x: torch.Tensor, a: float, n: int
) -> torch.Tensor:
    # The helper runs in the trace: the loop would read its answer there.
    flag = _equals_1(n > 5)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + flag
    return out


# Each way a called function asks the comparison: `==` and `!=` through the
# operator module and in a helper, an `if` on it, `==` of two tuples, a bool
# that the helper makes itself beside an expression (the symbolic int's
# method), a Python bool beside an expression, and a call in a host statement.
@pytest.mark.parametrize(
    ("function", "what"),
    [
        (_operator_eq, "eq()"),
        (_operator_ne, "ne()"),
        (_helper_equals_1, "_equals_1()"),
        (_helper_differs_from_0, "_differs_from_0()"),
        (_helper_branches_on_1, "_two_if_1()"),
        (_helper_compares_tuples, "_one_if_same()"),
        (_helper_makes_the_bool, "_one_if_same()"),
        (_helper_compares_a_size_bool, "_one_if_same()"),
        (_host_statement_calls_a_helper, "_equals_1()"),
    ],
)
def test_a_decided_comparison_in_a_function_the_kernel_calls_is_refused(
    function: Callable[..., torch.Tensor], what: str
) -> None:
    """A function that the kernel calls asks the same ``==``: of the bool it
    is given and 1, in an ``if``, of two tuples, of a bool it makes itself,
    of a Python bool and an integer expression.  The kernel held sympy's
    answer, also where a host statement made the call; binding it names the
    function now, and torch's four comparisons are torch's own again after
    the refused call."""
    _refused(
        function,
        f"{what} is not supported in a kernel where it asks `==` or `!=` of "
        "a symbolic bool and 0, 1 or an integer expression, or of a bool and "
        "a symbolic int",
    )
    assert _comparisons() == _TORCHS_COMPARISONS


def _equals_true(value: object) -> object:
    return value == True  # noqa: E712


def _comparisons_python_decides(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        b = n > 5
        # Another pair of plain values is unequal, ahead of the bool or
        # behind it; so are two tuples of other lengths and a tuple beside a
        # list: the answer is Python's whatever the bool is.
        out[0, tile] = x[tile] + ((b, 2) == (1, 1))
        out[1, tile] = x[tile] + ((2, b) == (1, 1))
        out[2, tile] = x[tile] + ((b, 1) == (1,))
        out[3, tile] = x[tile] + ((b,) == [1])
        # A member that is sure to match, behind one whose items ask.
        out[4, tile] = x[tile] + ((1, 2) in ((b, 1), (1, 2)))
        # No symbolic bool, and one object beside itself.
        out[5, tile] = x[tile] + ((1, 2) == (1, 2))
        out[6, tile] = x[tile] + ((b, n) == (b, n))
        # What the refusals say to write, in a function the kernel calls.
        out[7, tile] = x[tile] + operator.eq(b, True)
        out[8, tile] = x[tile] + _equals_true(b)
        out[9, tile] = x[tile] + operator.ne(b, 2)
    return out


@pytest.mark.parametrize("n", [9, 3])
def test_comparisons_of_sequences_that_python_decides_are_computed(
    n: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A comparison of sequences is refused only where the answer of the
    decided ``==`` can change its result, and a function the kernel calls
    only where it asks that ``==``."""
    out, x = _run(_comparisons_python_decides, (6,), tmp_path, monkeypatch, n)
    assert _comparisons() == _TORCHS_COMPARISONS
    answers = [0, 0, 0, 0, 1, 1, 1, n > 5, n > 5, 1]
    expected = torch.stack([x + float(answer) for answer in answers])
    torch.testing.assert_close(out[:10], expected)


def _membership_that_asks_no_decided_comparison(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        b = n > 5
        out[0, tile] = x[tile] + (b in (2, 3))
        out[1, tile] = x[tile] + (b not in (2, 3))
        # A member that is the left operand itself matches by identity,
        # before or after the member whose `==` sympy would decide.
        out[2, tile] = x[tile] + (b in (b, 1))
        out[3, tile] = x[tile] + (b not in (b, 1))
        out[4, tile] = x[tile] + (b in (1, b))
        out[5, tile] = x[tile] + (1 not in (b, 1))
        # A plain member equal to a plain left operand matches as well:
        # Python never compares `b`.
        out[6, tile] = x[tile] + (0 in (False, b))
        out[7, tile] = x[tile] + (0 not in (False, b))
    return out


@pytest.mark.parametrize("n", [9, 3])
def test_membership_that_asks_no_decided_comparison_is_computed(
    n: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No bool equals 2 or 3, where sympy's answer is Python's, and a tuple
    that holds the bool itself answers by identity."""
    out, x = _run(
        _membership_that_asks_no_decided_comparison, (6,), tmp_path, monkeypatch, n
    )
    answers = [0, 1, 1, 0, 1, 0, 1, 0]
    expected = torch.stack([x + answer for answer in answers])
    torch.testing.assert_close(out[:8], expected)


def _float_bool_beside_a_bool_or_a_float(
    out: torch.Tensor, x: torch.Tensor, a: float
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        above = a > 5.0
        out[0, tile] = x[tile] + ((a > 5.0) == True)  # noqa: E712
        out[1, tile] = x[tile] + ((a > 5.0) != False)  # noqa: E712
        out[2, tile] = x[tile] + (False == (a <= 5.0))  # noqa: E712, SIM300
        out[3, tile] = x[tile] + ((a > 5.0) == 0.0)
        out[4, tile] = x[tile] + (above is above)
    return out


@needs_ne_of_symbolic_bools
@pytest.mark.parametrize("a", [float("nan"), 7.0, 2.0])
def test_a_bool_that_compares_a_float_compares_with_a_bool_and_a_float(
    a: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The comparisons that the refusal names as the ones to write, a float
    beside the bool, and one name's identity with itself keep their path:
    they are computed, also for a NaN."""
    out, x = _run(
        _float_bool_beside_a_bool_or_a_float, (6.0,), tmp_path, monkeypatch, a
    )
    answers = [
        (a > 5.0) == True,  # noqa: E712
        (a > 5.0) != False,  # noqa: E712
        False == (a <= 5.0),  # noqa: E712, SIM300
        (a > 5.0) == 0.0,
        True,
    ]
    expected = torch.stack([x + float(answer) for answer in answers])
    torch.testing.assert_close(out[:5], expected)
